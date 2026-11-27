"""Train the N0-VTLA tactile predictor with the native PyTorch trainer."""

from n0vtla.models_pytorch.n0vtla_policy import N0VTLAPolicy
from scripts.train_pytorch import main

if __name__ == "__main__":
    main(model_class=N0VTLAPolicy)
