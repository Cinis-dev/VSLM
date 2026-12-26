# =============================================================================
# CELL 4 (optional) - CLEAN UP (deletes temporary data on this machine; your runs on Google Drive are kept)
# =============================================================================
DELETE_CODE = True       # also delete the downloaded code (run cell 1 afterwards to get the newest)
DELETE_DRIVE = False     # True = ALSO delete the whole My Drive/vslm folder (ALL runs and models!). Needs Drive mounted.

import importlib
import sys
sys.path.insert(0, "/content/vslm/colab")
import vslm_colab as v
importlib.reload(v)

v.reset(delete_code=DELETE_CODE, delete_drive=DELETE_DRIVE)
print("Run cell 1 to download the newest code and start again.")
