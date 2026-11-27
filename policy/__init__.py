"""TacMind policy integrations; upstream dependencies are imported only by workers."""

FRS_POLICIES = ("openpi", "tacmind0")
BASELINE_TYPES = ("act", "diffusion")
EXTERNAL_TYPES = ("openpi", "opendm", "n0-vtla", "act_tactile", "tacmind0")
POLICY_TYPES = (*BASELINE_TYPES, *EXTERNAL_TYPES)
