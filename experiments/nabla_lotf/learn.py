"""Policy updates in `sim.Sim`: first-order (NablaPO's recipe) and PPO, from the same networks."""

import copy
import time

import torch
from sim import Sim
from torch import nn

GAMMA, LAMBDA, MAX_TIME = 0.98, 0.95, 10.0


def mlp(sizes, norm=False):
    layers = []
    for a, b in zip(sizes[:-2], sizes[1:-1]):
        layers += [nn.Linear(a, b), *([nn.LayerNorm(b)] if norm else []), nn.ELU()]
    return nn.Sequential(*layers, nn.Linear(sizes[-2], sizes[-1]))


class Clip(torch.autograd.Function):
    """Identity; each world's gradient is clipped to `k` times the batch's median norm, non-finite ones dropped."""

    @staticmethod
    def forward(ctx, k, *xs):
        ctx.k = k
        return tuple(x.view_as(x) for x in xs)

    @staticmethod
    def backward(ctx, *gs):
        n = torch.cat([g.flatten(1) for g in gs], 1).norm(dim=1)
        ok = torch.isfinite(n)
        med = n[ok & (n > 0)].median() if (ok & (n > 0)).any() else n.new_tensor(1.0)
        c = torch.where(ok, (ctx.k * med / n.clamp(min=1e-12)).clamp(max=1.0), 0.0)
        return None, *[torch.nan_to_num(g, 0, 0, 0) * c.view(-1, *[1] * (g.dim() - 1)) for g in gs]


class Learner:
    def __init__(self, sim: Sim, ground, worlds=1024, horizon=24, lr=1e-3, starts=None, seed=0):
        """ground(n) samples n ground rows; starts(n), if given, gives states to start half of the episodes from."""
        torch.manual_seed(seed)
        self.sim, self.ground_fn, self.n, self.h, self.starts = sim, ground, worlds, horizon, starts
        self.actor = mlp([50, 256, 128, 128, 12]).to(sim.device)
        self.actor[-1].weight.data *= 0.1
        self.critic = mlp([55, 256, 256, 128, 1], norm=True).to(sim.device)
        self.log_std = nn.Parameter(torch.full((12,), -1.2, device=sim.device))
        self.sigma, self.delta, self.lr = 0.1, 0.03, lr
        self.set_lr(lr)
        self.restart()

    def set_lr(self, lr):
        self.opt = torch.optim.Adam([*self.actor.parameters(), self.log_std], lr)
        self.copt = torch.optim.Adam(self.critic.parameters(), 1e-3)

    def load(self, ck):
        self.actor.load_state_dict(ck["actor"])
        self.critic.load_state_dict(ck["critic"])

    def save(self):
        return copy.deepcopy(dict(actor=self.actor.state_dict(), critic=self.critic.state_dict()))

    def fresh(self, n):
        s = self.sim.reset(n)
        if self.starts is not None:
            r = self.starts(n)
            m = torch.rand(n, device=self.sim.device) < 0.5
            s = {k: torch.where(m.view(-1, *[1] * (v.dim() - 1)), r[k], v) for k, v in s.items()}
        return s

    def restart(self):
        self.s, self.g = self.fresh(self.n), self.ground_fn(self.n)
        self.s["t"] = MAX_TIME * torch.rand(self.n, device=self.sim.device)

    def vobs(self, s):
        """The critic also sees the ground."""
        g = self.g * self.g.new_tensor([1.0, 10.0, 0.5, 0.01, 0.0005])
        return torch.cat([self.sim.obs(s), g], 1)

    def advance(self, s, fell):
        """Reset the worlds that fell or timed out; resample some commands."""
        out = s["t"] > MAX_TIME
        done = fell | out
        new = self.fresh(self.n)
        s = {k: torch.where(done.view(-1, *[1] * (v.dim() - 1)), new[k], v) for k, v in s.items()}
        self.g = torch.where(done[:, None], self.ground_fn(self.n), self.g)
        flip = torch.rand(self.n, 1, device=self.sim.device) < 0.005
        s["cmd"] = torch.where(flip, new["cmd"], s["cmd"])
        return s, out & ~fell

    def fit_critic(self, obs, target, steps=8):
        for i in torch.randint(len(obs), (steps, min(len(obs), 8192)), device=obs.device):
            loss = (self.critic(obs[i])[:, 0] - target[i]).square().mean()
            self.copt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
            self.copt.step()

    @torch.no_grad()
    def targets(self, r, v, vn, fell, cut):
        """TD(lambda) returns; `cut` ends the trace without ending the return."""
        ret, last = torch.zeros_like(r), vn[-1]
        for t in reversed(range(len(r))):
            mix = torch.where(cut[t], vn[t], (1 - LAMBDA) * vn[t] + LAMBDA * last)
            last = ret[t] = r[t] + GAMMA * mix * ~fell[t]
        return ret

    def first_order(self):
        """One window: backpropagate the return to the actions, then regress the policy on improved actions."""
        s = {k: v.detach() for k, v in self.s.items()}
        obs, acts, vo, rs, fs, cuts, vn, J, disc = [], [], [], [], [], [], [], 0.0, 1.0
        for _ in range(self.h):
            s["qpos"], s["qvel"] = Clip.apply(3.0, s["qpos"], s["qvel"])
            o = self.sim.obs(s)
            a = self.actor(o) + self.sigma * torch.randn(self.n, 12, device=o.device)
            a.retain_grad()
            vo.append(self.vobs(s).detach())
            s2, r, fell = self.sim.step(s, a, self.g)
            J = J + disc * r
            nxt = self.vobs(s2)
            value = self.critic(nxt)[:, 0]
            obs.append(o.detach())
            acts.append(a)
            rs.append(r.detach())
            fs.append(fell)
            s, out = self.advance(s2, fell)
            J = J + torch.where(out, GAMMA * disc * value, 0.0)
            disc = torch.where(fell | out, 1.0, GAMMA * disc)
            vn.append(value.detach().nan_to_num())
            cuts.append(out)
        J = J + torch.where(fell | out, 0.0, disc * value)
        (-J[torch.isfinite(J)].sum()).backward()
        g = torch.stack([-a.grad for a in acts]).flatten(0, 1)
        n = g.norm(dim=1)
        ok = torch.isfinite(n)
        g = torch.where(ok[:, None], g, 0.0) * (3 * n[ok].median() / n.clamp(min=1e-12)).clamp(
            max=1
        )[:, None].nan_to_num(0)
        y = torch.stack(acts).detach().flatten(0, 1) + self.delta * g / g.square().mean().sqrt()
        x = torch.cat(obs)
        for i in torch.randint(len(x), (8, min(len(x), 8192)), device=x.device):
            loss = (self.actor(x[i]) - y[i]).square().sum(1).mean()
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.opt.step()
        rs, fs, vn = torch.stack(rs), torch.stack(fs), torch.stack(vn)
        self.copt.zero_grad()
        self.fit_critic(torch.cat(vo), self.targets(rs, None, vn, fs, torch.stack(cuts)).flatten())
        self.s = {k: v.detach() for k, v in s.items()}
        return rs.mean(), fs.float().mean() / 0.02

    def ppo(self):
        s, buf = self.s, []
        with torch.no_grad():
            for _ in range(self.h):
                o, vo = self.sim.obs(s), self.vobs(s)
                d = torch.distributions.Normal(self.actor(o), self.log_std.exp())
                a = d.sample()
                s2, r, fell = self.sim.step(s, a, self.g)
                vn = self.critic(self.vobs(s2))[:, 0].nan_to_num()  # a diverged world has fallen
                s, out = self.advance(s2, fell)
                buf.append(
                    (o, vo, a, d.loc, d.log_prob(a).sum(1), r, fell, out, vn, self.critic(vo)[:, 0])
                )
            o, vo, a, mu, lp, r, fell, out, vn, v = (torch.stack(x) for x in zip(*buf))
            ret = self.targets(r, v, vn, fell, out)
            adv = ret - v
            adv = ((adv - adv.mean()) / adv.std()).flatten()
            o, vo, a, mu = (x.flatten(0, 1) for x in (o, vo, a, mu))
            lp, ret, std = lp.flatten(), ret.flatten(), self.log_std.exp().clone()
        for _ in range(5):
            for i in torch.randperm(len(o), device=o.device).chunk(4):
                d = torch.distributions.Normal(self.actor(o[i]), self.log_std.exp())
                new = d.log_prob(a[i]).sum(1)
                ratio = (new - lp[i]).exp()
                loss = -torch.min(ratio * adv[i], ratio.clamp(0.8, 1.2) * adv[i]).mean()
                loss = loss - 0.002 * d.entropy().sum(1).mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
                self.opt.step()
                with torch.no_grad():  # rsl_rl's adaptive rate
                    old = torch.distributions.Normal(mu[i], std)
                    kl = torch.distributions.kl_divergence(old, d).sum(1).mean()
                    f = 1 / 1.5 if kl > 0.02 else 1.5 if kl < 0.005 else 1.0
                    for p in self.opt.param_groups:
                        p["lr"] = min(1e-2, max(1e-5, p["lr"] * f))
        self.fit_critic(vo, ret, 20)
        self.s = s
        return r.mean(), fell.float().mean() / 0.02

    def run(self, seconds, how="first_order", marks=(), log=10.0):
        """Train for `seconds` of wall time; returns the policy at each of `marks` [s]."""
        out, marks, t0, i, nxt = {}, sorted(marks), time.time(), 0, log
        while (t := time.time() - t0) < seconds or marks:
            while marks and t >= marks[0]:
                out[marks.pop(0)] = self.save()
            if t >= seconds and not marks:
                break
            rew, falls = getattr(self, how)()
            torch.cuda.synchronize()
            i += 1
            if t > nxt:
                nxt += log
                print(
                    f"  {how} {t:6.1f}s it {i:5d} reward {rew:.3f} falls/s {falls:.4f}", flush=True
                )
        return out
