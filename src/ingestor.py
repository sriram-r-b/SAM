import os
import sys
import time
import gspread
from oauth2client.service_account import ServiceAccountCredentials
from dotenv import load_dotenv
from run_pipeline import run_single_outreach

def get_sheets_client():
    creds_file = os.environ.get("GOOGLE_SHEETS_CREDS_FILE")
    scope = ['https://spreadsheets.google.com/feeds', 'https://www.googleapis.com/auth/drive']
    creds = ServiceAccountCredentials.from_json_keyfile_name(creds_file, scope)
    return gspread.authorize(creds)

def run_batch_ingest(limit=10):
    """
    Reads 'Apollo Contacts ' from Google Sheets, finds unprocessed rows,
    runs the pipeline, and updates the Sheet.
    """
    load_dotenv()
    sheets_id = os.environ.get("GOOGLE_SHEETS_ID")
    client = get_sheets_client()
    spreadsheet = client.open_by_key(sheets_id)
    # Note the trailing space in the sheet name as seen in the logs
    worksheet = spreadsheet.worksheet("Apollo Contacts ")
    
    records = worksheet.get_all_records()
    headers = worksheet.row_values(1)
    
    if "SAM_Processed" not in headers:
        worksheet.update_cell(1, len(headers) + 1, "SAM_Processed")
        processed_col_idx = len(headers) + 1
    else:
        processed_col_idx = headers.index("SAM_Processed") + 1

    count = 0
    print(f"--- Starting Batch Ingestion from Sheets (Limit: {limit}) ---")
    
    for i, row in enumerate(records):
        r_idx = i + 2 # 1-based index, skipping header
        
        if count < limit and str(row.get("SAM_Processed")).lower() != "true":
            first_name = row.get("First Name", "")
            last_name = row.get("Last Name", "")
            company_name = row.get("Company Name", "")
            email = row.get("Email", "")
            target_name = f"{first_name} {last_name}".strip()
            
            if not email or not company_name:
                print(f"Skipping row {r_idx} with missing data.")
                continue
            
            print(f"\n[{count+1}/{limit}] Processing: {target_name} at {company_name} ({email})")
            
            try:
                # Run the full LangGraph pipeline
                run_single_outreach(company_name, target_name, email)
                
                # Mark as processed
                print(f"Marking {target_name} as processed in Sheets (Col {processed_col_idx})...")
                worksheet.update_cell(r_idx, processed_col_idx, "True")
                
                count += 1
                # Small jitter to avoid hitting Sheets API limits
                time.sleep(2)
            except Exception as e:
                print(f"Error processing {target_name}: {e}")
            
    print(f"\n--- Batch Ingestion Complete. Processed {count} new contacts from Sheets. ---")

if __name__ == "__main__":
    limit = 10
    if len(sys.argv) > 1:
        try:
            limit = int(sys.argv[1])
        except:
            pass
    run_batch_ingest(limit)
