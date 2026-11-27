"""Use the same study engine with the immutable local-b probe corpus."""
from . import study
from .corpus import ROOT

study.CONFIG = ROOT / "configs/study_b_probe.yaml"
study.CORPUS = ROOT / "datasets/local-b-probe-20261019/manifest.json"
study.FROZEN = ROOT / "datasets/frozen-b-probe-20261019.json"


if __name__ == "__main__":
    study.main()
