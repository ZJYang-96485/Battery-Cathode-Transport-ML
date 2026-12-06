"""Optional MP client setup; cached transport modeling never calls it automatically."""
import os
from pathlib import Path
def client():
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent/'.env',override=False)
    key=os.getenv('MP_API_KEY')
    if not key:raise RuntimeError('Set your own MP_API_KEY in .env; never commit or print the key.')
    from mp_api.client import MPRester
    return MPRester(key)
