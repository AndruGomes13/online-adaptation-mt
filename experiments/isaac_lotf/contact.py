"""The simulator's ground, learned from the robot's log through it: a floor and a resistance to the legs."""

import copy
import time

import torch
from arena import windows
from sensors import restore
from sim import ACTION_SCALE, DT, MOTOR_STEPS, RIGID, Sim, State, rotate, rotate_inv

FRICTION = 0.6  # of the rigid floor before any data
DRAG = 400.0  # [N s/m] at most, on each point
# [m] up the leg from the foot's lowest point, and the mass [kg] a force there moves at least
POINTS = ((0.0, 0.3), (0.15, 1.0))

DELAYS = range(4)  # [control steps] tried


class Clip(torch.autograd.Function):
    """Identity; each world's gradient is clipped to 3 times the batch's median norm, non-finite ones dropped."""

    @staticmethod
    def forward(ctx, *xs):  # noqa: ANN001, ANN002, ANN205
        return tuple(x.view_as(x) for x in xs)

    @staticmethod
    def backward(ctx, *grads):  # noqa: ANN001, ANN002, ANN205
        norm = torch.cat([g.flatten(1) for g in grads], 1).norm(dim=1)
        ok = torch.isfinite(norm)
        median = norm[ok & (norm > 0)].median() if (ok & (norm > 0)).any() else norm.new_ones(())
        scale = torch.where(ok, (3 * median / norm.clamp(min=1e-12)).clamp(max=1.0), 0.0)
        return tuple(g.nan_to_num(0, 0, 0) * scale.view(-1, *[1] * (g.dim() - 1)) for g in grads)


class Contact(torch.nn.Module):
    """The ground's resistance to each leg, from that leg's state and torques; one network for all legs.

    It outputs drags against the velocity of two points of the leg, the foot and the shank above it, so it can slow
    a leg down but never drive it: a free force makes simulated robots fall on grounds where the real one walks.
    """

    def __init__(self, sim: Sim, members: int = 3) -> None:
        super().__init__()
        self.sim = sim
        self.nets = torch.nn.ModuleList(
            torch.nn.Sequential(
                torch.nn.Linear(28, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, 128),
                torch.nn.ELU(),
                torch.nn.Linear(128, 3 * len(POINTS)),
            )
            for _ in range(members)
        )
        for net in self.nets:
            net[-1].weight.data *= 0.01
            net[-1].bias.data.zero_()
        # the rigid floor's, learned with the force: the solver holds a foot that sticks better than a network can
        self.log_friction = torch.nn.Parameter(torch.tensor(FRICTION).log())
        # its height and softness too: a deep hard bottom, or a soft surface that the feet sink into
        self.floor = torch.nn.Parameter(torch.zeros(()))
        self.log_solref = torch.nn.Parameter(torch.tensor(RIGID).log())
        # which network each world takes; their mean without
        self.member: torch.Tensor | None = None
        self.to(sim.device)

    def split(self, n: int) -> None:
        """Give each of `n` worlds one of the networks: they differ where the log says little."""
        self.member = torch.arange(n, device=self.sim.device) % max(1, len(self.nets))

    def use(self) -> None:
        """Make this the simulator's ground."""
        self.sim.contact = self if len(self.nets) else None
        self.sim.floor = self.floor
        self.sim.solref = self.log_solref.exp()

    def friction(self, n: int) -> torch.Tensor:
        return self.log_friction.exp().expand(n).contiguous()

    def forward(
        self, q: torch.Tensor, v: torch.Tensor, tau: torch.Tensor, before: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        """The force and torque on each shank at its foot's centre, world frame.

        `before`: the feet (`Sim.feet`) when the control step began; a ground may change once per step.
        """
        n = len(q)
        foot, vel, _, spin = self.sim.feet(q, v)
        quat = q[:, None, 3:7].expand(n, 4, 4)
        up = rotate_inv(quat, torch.zeros_like(foot) + foot.new_tensor([0, 0, 1]))
        height = 20 * foot[..., 2:]
        inputs = [
            height.clamp(-3, 3),
            height.clamp(-0.1, 0),
            2 * rotate_inv(quat, vel).clamp(-3, 3),
            up,
            rotate_inv(quat, v[:, None, :3].expand(n, 4, 3)),
            2 * (q[:, 7:] - self.sim.q0).view(n, 4, 3),
            0.1 * v[:, 6:].view(n, 4, 3),
            0.02 * tau.view(n, 4, 3),
            torch.eye(4, device=q.device).expand(n, 4, 4),
            (20 * before[0][..., 2:]).clamp(-3, 3),
            2 * rotate_inv(quat, before[1]).clamp(-3, 3),
        ]
        x = torch.cat(inputs, -1)
        out = torch.stack([net(x) for net in self.nets])
        if self.member is None:
            out = out.mean(0)
        else:
            out = out[self.member, torch.arange(n, device=q.device)]
        near = torch.sigmoid(10 * (0.5 - height))  # none on a foot more than ~2.5 cm up
        force = torque = torch.zeros_like(foot)
        for (up_leg, mass), drag in zip(POINTS, out.chunk(len(POINTS), -1), strict=True):
            arm = torch.zeros_like(foot) + foot.new_tensor([0, 0, up_leg])
            drag = DRAG * near * torch.sigmoid(4 * drag - 4)
            # as implicit integration would: held over a motor step, a strong drag would throw the leg back
            drag = drag / (1 + drag * DT / MOTOR_STEPS / mass)
            speed = rotate_inv(quat, vel + torch.linalg.cross(spin, arm))
            f = -rotate(quat, drag * speed)
            lever = arm - foot.new_tensor([0, 0, self.sim.radius])
            force, torque = force + f, torque + torch.linalg.cross(lever, f)
        return torch.cat([force, torque], -1)


def lowest_foot(sim: Sim, log: State) -> float:
    """How deep the feet sank [m, <= 0]: the rigid floor goes there. A foot's slower half, as fast ones punch through."""
    foot, vel, *_ = sim.feet(log["q"], log["v"])
    slow = vel.norm(dim=-1) < vel.norm(dim=-1).median()
    return min(0.0, foot[..., 2][slow].quantile(0.02).item())


def replay(sim: Sim, start: State, after: State, mu: torch.Tensor, clip: bool) -> torch.Tensor:
    """Error of the simulated steps against the robot's, per window (log scale: a few bad windows do not rule)."""
    # loose on the joint speeds: the robot's stance knees chatter
    scale = mu.new_tensor([0.1] * 3 + [0.3] * 3 + [3.0] * 12)
    s, error = start, mu.new_zeros(len(mu))
    for t in range(after["act"].shape[1]):
        s = sim.step(s, sim.q0 + ACTION_SCALE * after["act"][:, t], mu)
        if clip:
            keys = ("q", "v", "h", "c")
            s = s | dict(zip(keys, Clip.apply(*(s[k] for k in keys)), strict=True))
        e = ((s["v"] - after["v"][:, t]) / scale).square().mean(1)
        e = e + ((s["q"][:, 7:] - after["q"][:, t, 7:]) / 0.03).square().mean(1)
        e = e + ((s["q"][:, 2] - after["q"][:, t, 2]) / 0.01).square()
        error = error + torch.log1p(e.nan_to_num(1e6))
    return error / after["act"].shape[1]


def batch(logs: list[State], k: int) -> tuple[State, State]:
    parts = [windows(log, k) for log in logs]
    start, after = ({n: torch.cat([p[i][n] for p in parts]) for n in parts[0][i]} for i in (0, 1))
    return start, after


SOFT = (0.08, 0.5)  # solref of the soft start


def fit_contact(
    sim: Sim, logs: list[State], steps: int, old: Contact | None, members: int = 3
) -> tuple[Contact, list[float]]:
    """The ground that replays the logs best, and the errors of all that were fitted.

    They start from a hard bottom at the depth the feet sank to, from a soft surface, and from the last round's.
    """
    starts = []
    for floor, solref in ((min(lowest_foot(sim, log) for log in logs), RIGID), (0.0, SOFT)):
        contact = Contact(sim, members)
        contact.floor.data.fill_(floor)
        contact.log_solref.data.copy_(torch.tensor(solref).log())
        starts.append(contact)
    if old is not None:
        starts.append(Contact(sim, members))
        starts[-1].load_state_dict(old.state_dict())
    errors = [descend(contact, logs, steps) for contact in starts]
    best = starts[errors.index(min(errors))]
    best.use()
    return best, errors


def descend(
    contact: Contact, logs: list[State], steps: int, k: int = 2, rate: float = 1e-3
) -> float:
    """Fit to four fifths of the logs, and keep the weights that replay the other fifth best; their error on it.

    Over longer windows than two control steps the gradient through the contacts is too rough to descend.
    """
    sim, size = contact.sim, 256
    start, after = batch(logs, k)
    n = len(after["act"])
    last = torch.arange(n, device=sim.device) // 25 % 5 == 4  # of every 2.5 s, the last half second
    held = tuple({name: x[last] for name, x in d.items()} for d in (start, after))
    start, after = ({name: x[~last] for name, x in d.items()} for d in (start, after))
    groups = [
        {"params": contact.nets.parameters(), "lr": rate},
        {"params": [contact.log_friction, contact.log_solref], "lr": 20 * rate},
        {"params": [contact.floor], "lr": 0.2 * rate},  # [m]
    ]
    optimizer = torch.optim.Adam(groups)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, rate / 20)
    errors, best = [], copy.deepcopy(contact.state_dict())
    for step in range(steps + 1):
        contact.use()
        if step % 10 == 0:
            contact.member = None
            with torch.no_grad():
                mu = contact.friction(len(held[1]["act"]))
                errors.append(replay(sim, *held, mu, clip=False).mean().item())
            if errors[-1] == min(errors):
                best = copy.deepcopy(contact.state_dict())
        contact.split(size)
        i = torch.randint(len(after["act"]), (size,), device=sim.device)
        pick = [{name: x[i] for name, x in d.items()} for d in (start, after)]
        loss = replay(sim, *pick, contact.friction(size), clip=True).mean()
        optimizer.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(contact.parameters(), 1.0)
        if torch.isfinite(norm):
            optimizer.step()
            contact.log_friction.data.clamp_(-4.0, 0.3)
            low, high = torch.tensor(((0.005, 0.1), (0.3, 3.0)), device=sim.device).log()
            contact.log_solref.data.clamp_(low, high)
        schedule.step()
    contact.load_state_dict(best)
    contact.member = None
    return min(errors)


@torch.no_grad()
def fit_friction(sim: Sim, logs: list[State], k: int = 5) -> tuple[float, dict[float, float]]:
    """System identification for comparison: the rigid floor's friction that replays the logs best."""
    start, after = batch(logs, k)
    errors = {}
    for mu in torch.logspace(-1.7, 0.1, 25).tolist():
        row = torch.full((len(after["act"]),), mu, device=sim.device)
        errors[round(mu, 4)] = replay(sim, start, after, row, clip=False).mean().item()
    return min(errors, key=errors.__getitem__), errors


@torch.no_grad()
def find_delay(sim: Sim, log: State, mu: float) -> tuple[int, list[float]]:
    """How old the readings are: the delay under which the simulator follows the log best; and all their errors."""
    errors = []
    for delay in DELAYS:
        start, after = windows(restore(sim, log, delay, True), 2)
        row = torch.full((len(after["act"]),), mu, device=sim.device)
        errors.append(replay(sim, start, after, row, clip=False).mean().item())
    return errors.index(min(errors)), errors


def timed(f, *args):  # noqa: ANN001, ANN002, ANN201
    start = time.time()
    out = f(*args)
    torch.cuda.synchronize()
    return out, time.time() - start
