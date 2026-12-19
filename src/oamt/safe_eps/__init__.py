"""Safe online adaptation of a physical robustness budget eps.

The policy reads eps, the bound on the external force on its base as a share of `EpsilonCommandCfg.max_force`, and
trains under pushes drawn within it. At deployment a tuner (`tuner`) sets eps from a momentum observer's estimate of
that force (`observer`) and from safety margins. `tuner` and `observer` are plain torch, without Isaac Lab, so they
also run on macOS.
"""
