# =============================================================================
# CELL 4 (optional) - FULL RESET (deletes the training progress on this machine; the cells stay)
# =============================================================================
DELETE_CODE = True       # also delete the downloaded code (run cell 1 afterwards to get the newest)
DELETE_DRIVE = False     # True = ALSO delete the My Drive/vslm folder (saved models and backups). Needs Drive mounted.

import importlib
import sys
sys.path.insert(0, "/content/vslm/colab")
import vslm_colab as v
importlib.reload(v)

v.reset(delete_code=DELETE_CODE, delete_drive=DELETE_DRIVE)
print("Run cell 1 to download the newest code and start again.")
