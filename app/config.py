import os

from dotenv import load_dotenv

load_dotenv()

CHECKPOINTER_DB = os.getenv("CHECKPOINTER_DB", "data/checkpoints_DB.db")
