import os
from dotenv import load_dotenv
from src.utils import process_approved_emails

def run_dispatcher_once():
    """
    Runs the dispatcher one time to process any pending actions and exits.
    """
    load_dotenv()
    
    print("--- SAM Dispatcher (Single Run) ---")
    print("Checking Google Sheet for actions (APPROVED, Follow-ups, etc.)...")
    
    try:
        process_approved_emails()
        print("Done.")
    except Exception as e:
        print(f"Dispatcher Error: {e}")

if __name__ == "__main__":
    run_dispatcher_once()
