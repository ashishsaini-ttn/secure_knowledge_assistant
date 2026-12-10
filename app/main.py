from pathlib import Path

import numpy as np

from app.api import create_app
from app.config import ROOT

app = create_app()

index_dir = ROOT / "data" / "index"
index_dir.mkdir(parents=True, exist_ok=True)
np.save(index_dir / "embeddings.npy", app.state.kb.embeddings)
