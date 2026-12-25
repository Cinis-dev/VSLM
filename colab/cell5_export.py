# =============================================================================
# CELL 5 (optional) - MAKE A .model FILE FROM A CHECKPOINT (then it offers to save it to Google Drive)
# =============================================================================
CKPT_FILE = "auto"   # "auto" = the chat-tuned checkpoint if it exists, else the newest pretraining checkpoint (raw)
OUT_FILE = "auto"    # "auto" = vslm.model (chat-tuned) or vslm_raw.model (raw); or a name like "my_model.model"

import importlib
import sys
sys.path.insert(0, "/content/vslm/colab")
import vslm_colab as v
importlib.reload(v)

v.export(ckpt_file=CKPT_FILE, out_name=OUT_FILE)
