import os
import time
import random
import requests
import base64
import pickle
import json
import logging
import imaplib
import email
from datetime import datetime
from typing import Optional, List, Any, Dict
from email.mime.text import MIMEText
from googleapiclient.discovery import build
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
import gspread
from oauth2client.service_account import ServiceAccountCredentials
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from tavily import TavilyClient
from duckduckgo_search import DDGS

# --- LOGGING SETUP ---
log_dir = "logs"
os.makedirs(log_dir, exist_ok=True)
log_file = os.path.join(log_dir, f"sam_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

# Create logger
logger = logging.getLogger("SAM")
logger.setLevel(logging.DEBUG)

# File handler
fh = logging.FileHandler(log_file)
fh.setLevel(logging.DEBUG)

# Console handler
ch = logging.StreamHandler()
ch.setLevel(logging.DEBUG)

# Formatter
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter)
ch.setFormatter(formatter)

# Add handlers
logger.addHandler(fh)
logger.addHandler(ch)

class LLMManager:
    """Manages a pool of LLM resources."""
    def __init__(self):
        self.resource_pool = [
            ("openrouter", "openrouter/free"),
            ("google", "gemma-3-27b-it"),
            ("google", "gemma-4-31b-it"),
            ("groq", "llama-3.1-8b-instant"),
            ("groq", "llama-3.3-70b-versatile"),
            ("groq", "meta-llama/llama-4-scout-17b-16e-instruct"),
            ("groq", "qwen/qwen3-32b"),
            ("nvidia", "meta/llama-3.1-405b-instruct"),
            ("mistral", "mistral-large-latest")
        ]
        self.providers_config = {
            "openrouter": {"api_key_env": "OPENROUTES_API_KEY", "base_url": "https://openrouter.ai/api/v1"},
            "groq": {"api_key_env": "GROQ_API_KEY", "base_url": "https://api.groq.com/openai/v1"},
            "nvidia": {"api_key_env": "NVIDIA_API_KEY", "base_url": "https://integrate.api.nvidia.com/v1"},
            "mistral": {"api_key_env": "MISTRAL_API_KEY", "base_url": "https://api.mistral.ai/v1"},
            "google": {"api_key_env": "GEMINI_API_KEY"}
        }
        self.blacklisted_resources = set()

    def get_llm_instance(self, provider: str, model: str, temperature: float = 0.0, tools: Optional[List[Any]] = None):
        config = self.providers_config.get(provider)
        if not config: return None
        api_key = os.environ.get(config["api_key_env"])
        if not api_key: return None
        if provider == "google":
            llm = ChatGoogleGenerativeAI(model=model, temperature=temperature, google_api_key=api_key)
        else:
            llm = ChatOpenAI(model=model, temperature=temperature, openai_api_key=api_key, openai_api_base=config["base_url"], max_retries=0)
        if tools: llm = llm.bind_tools(tools)
        return llm

    def invoke_with_fallback(self, messages: List[Any], temperature: float = 0.0, tools: Optional[List[Any]] = None):
        available_resources = [r for r in self.resource_pool if r not in self.blacklisted_resources]
        random.shuffle(available_resources)
        
        # Log Input
        logger.debug("--- LLM CALL START ---")
        
        for provider, model in available_resources:
            # Gemini Fix: Convert SystemMessage to HumanMessage if needed
            current_messages = []
            if provider == "google":
                for m in messages:
                    if isinstance(m, SystemMessage):
                        current_messages.append(HumanMessage(content=f"SYSTEM INSTRUCTIONS:\n{m.content}"))
                    else:
                        current_messages.append(m)
            else:
                current_messages = messages

            msg_str = "\n".join([f"[{type(m).__name__}]: {m.content}" for m in current_messages])
            logger.debug(f"INPUT ({provider}:{model}):\n{msg_str}")

            llm = self.get_llm_instance(provider, model, temperature, tools)
            if not llm: continue
            try:
                logger.info(f"Attempting LLM call with {provider}:{model}")
                time.sleep(random.uniform(0.1, 0.5))
                response = llm.invoke(current_messages)
                
                # Robust output handling: handle list content (Gemini)
                content = response.content
                if isinstance(content, list):
                    # Combine text parts if it's a list
                    content = " ".join([c.get("text", "") if isinstance(c, dict) else str(c) for c in content])
                
                # Log Output
                logger.debug(f"OUTPUT from {provider}:{model}:\n{content}")
                if hasattr(response, 'tool_calls') and response.tool_calls:
                    logger.debug(f"TOOL CALLS: {response.tool_calls}")
                logger.debug("--- LLM CALL END ---")
                
                # Update response content to string for consistency
                response.content = content
                return response
            except Exception as e:
                if "429" in str(e) or "rate limit" in str(e).lower():
                    logger.warning(f"RATE LIMIT hit for {provider}:{model}. Blacklisting.")
                    self.blacklisted_resources.add((provider, model))
                    continue
                else:
                    logger.error(f"Error with {provider}:{model}: {e}")
                    continue
        
        raise Exception("All LLM resources failed.")

_manager = LLMManager()
def invoke_llm(messages: List[Any], temperature: float = 0.0, tools: Optional[List[Any]] = None):
    return _manager.invoke_with_fallback(messages, temperature=temperature, tools=tools)

def tavily_search(query: str) -> str:
    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key: return "Error: TAVILY_API_KEY missing."
    try:
        tavily = TavilyClient(api_key=api_key)
        response = tavily.search(query=query, search_depth="advanced", max_results=5)
        results = response.get("results", [])
        return "\n---\n".join([f"Title: {item.get('title')}\nLink: {item.get('url')}\nContent: {item.get('content')}\n" for item in results])
    except Exception as e: return f"Error: {e}"

def serpstack_search(query: str) -> str:
    api_key = os.environ.get("SERPSTACK_API_KEY")
    if not api_key: return "Error: SERPSTACK_API_KEY missing."
    try:
        response = requests.get("http://api.serpstack.com/search", params={"access_key": api_key, "query": query, "num": 5})
        results = response.json().get("organic_results", [])
        return "\n---\n".join([f"Title: {item.get('title')}\nLink: {item.get('url')}\nSnippet: {item.get('snippet')}\n" for item in results])
    except Exception as e: return f"Error: {e}"

def ddg_search(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=5))
            return "\n---\n".join([f"Title: {item.get('title')}\nLink: {item.get('href')}\nSnippet: {item.get('body')}\n" for item in results])
    except Exception as e: return f"Error: {e}"

@tool
def search_web(query: str) -> str:
    """Robust search fallback."""
    res = tavily_search(query)
    if not res.startswith("Error"): return res
    res = serpstack_search(query)
    if not res.startswith("Error"): return res
    return ddg_search(query)

def get_gmail_service():
    creds = None
    token_file = "token.pickle"
    client_secret_file = "gmail_client_secret_981807072092-djm5b364b5am50scojjhlscjp1apihvs.apps.googleusercontent.com.json"
    # Scopes required: send for sending, readonly/modify for thread/message retrieval
    scopes = ["https://www.googleapis.com/auth/gmail.send", "https://www.googleapis.com/auth/gmail.readonly", "https://www.googleapis.com/auth/gmail.modify"]
    
    if os.path.exists(token_file):
        with open(token_file, "rb") as token: creds = pickle.load(token)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token: creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(client_secret_file, scopes)
            creds = flow.run_local_server(port=0)
        with open(token_file, "wb") as token: pickle.dump(creds, token)
    return build("gmail", "v1", credentials=creds)

def send_email_rest(to: str, subject: str, body: str, thread_id: Optional[str] = None, in_reply_to: Optional[str] = None) -> Dict[str, str]:
    """Sends email, supporting threading/replies."""
    logger.info(f"Preparing to send email to {to}. Thread ID: {thread_id}, In-Reply-To: {in_reply_to}")
    try:
        service = get_gmail_service()
        
        # Simple Markdown-to-HTML conversion for line breaks and bolding
        html_body = body.replace("\n", "<br>")
        import re
        html_body = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", html_body)
        
        message = MIMEText(html_body, "html")
        message["to"] = to
        message["from"] = "sriram.r.b.6.assistant@gmail.com"
        message["subject"] = subject if not in_reply_to else subject # Threading works best with exact same subject
        
        if in_reply_to:
            logger.info(f"Fetching original message headers for threading: {in_reply_to}")
            try:
                # We need the real Message-ID header from the first message
                orig_msg = service.users().messages().get(userId="me", id=in_reply_to).execute()
                headers = orig_msg.get("payload", {}).get("headers", [])
                real_msg_id = next((h["value"] for h in headers if h["name"].lower() == "message-id"), None)
                
                if real_msg_id:
                    logger.info(f"Setting threading headers. In-Reply-To/References: {real_msg_id}")
                    message["In-Reply-To"] = real_msg_id
                    message["References"] = real_msg_id
                else:
                    logger.warning(f"Could not find Message-ID for {in_reply_to}. Using threadId fallback.")
                    # Fallback if no Message-ID: Use the API ID as a placeholder (less likely to work but better than nothing)
                    ref_id = f"<{in_reply_to}@mail.gmail.com>"
                    message["In-Reply-To"] = ref_id
                    message["References"] = ref_id
            except Exception as e:
                logger.error(f"Failed to fetch original message headers: {e}")
                # Fallback to simple threading
                ref_id = f"<{in_reply_to}@mail.gmail.com>"
                message["In-Reply-To"] = ref_id
                message["References"] = ref_id
        
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        body_data = {"raw": raw}
        if thread_id: body_data["threadId"] = thread_id
        
        sent = service.users().messages().send(userId="me", body=body_data).execute()
        logger.info(f"Email sent successfully. New Message ID: {sent['id']}, Thread ID: {sent['threadId']}")
        return {"status": "SUCCESS", "id": sent["id"], "threadId": sent["threadId"]}
    except Exception as e:
        logger.error(f"Error sending email: {e}")
        return {"status": f"Error: {e}"}

def check_for_replies(thread_id: str, my_email: str) -> bool:
    """Checks if the target has replied to the thread."""
    logger.debug(f"Checking Gmail API for replies in thread: {thread_id}")
    try:
        service = get_gmail_service()
        thread = service.users().threads().get(userId="me", id=thread_id).execute()
        messages = thread.get("messages", [])
        
        logger.debug(f"Thread {thread_id} has {len(messages)} messages.")
        # If there's more than 1 message, it's either a reply or a follow-up we sent
        if len(messages) <= 1:
            return False
            
        for msg in messages:
            headers = msg.get("payload", {}).get("headers", [])
            from_header = next((h["value"] for h in headers if h["name"].lower() == "from"), "")
            logger.debug(f"Message {msg['id']} From: {from_header}")
            # If the sender is NOT my assistant email, it's a real reply
            if my_email.lower() not in from_header.lower():
                logger.info(f"Reply detected in Gmail thread {thread_id} from {from_header}")
                return True
        return False
    except Exception as e:
        logger.error(f"Error checking Gmail replies: {e}")
        return False

def check_main_email_imap(target_email: str, target_name: str) -> bool:
    """Checks the main Sriram email via IMAP for calendar invites or replies."""
    logger.debug(f"Checking IMAP for target: {target_email} ({target_name})")
    user = os.environ.get("MAIN_EMAIL_IMAP_USER")
    password = os.environ.get("MAIN_EMAIL_IMAP_PASS")
    if not user or not password:
        logger.warning("IMAP credentials missing.")
        return False
    try:
        mail = imaplib.IMAP4_SSL("imap.gmail.com")
        mail.login(user, password)
        
        # Check Inbox first
        mail.select("inbox")
        
        # Search for Email Address
        status, messages = mail.search(None, 'TEXT', f'"{target_email}"')
        if status == "OK" and messages[0]:
            logger.info(f"IMAP: Found match for email {target_email}")
            mail.logout()
            return True
            
        # Search for Target Name (common in calendar invites)
        if target_name:
            status, messages = mail.search(None, 'TEXT', f'"{target_name}"')
            if status == "OK" and messages[0]:
                logger.info(f"IMAP: Found match for name {target_name}")
                mail.logout()
                return True
            
        # Fallback: All Mail
        try:
            mail.select('"[Gmail]/All Mail"')
            status, messages = mail.search(None, 'TEXT', f'"{target_email}"')
            if status == "OK" and messages[0]:
                mail.logout()
                return True
        except:
            pass
            
        mail.logout()
        return False
    except Exception as e:
        logger.error(f"IMAP Error: {e}")
        return False

def check_assistant_general_search(target_email: str) -> bool:
    """Checks Assistant account for any email from or mentioning the target."""
    logger.debug(f"Checking Assistant Gmail for ANY mention of: {target_email}")
    try:
        service = get_gmail_service()
        # Search for the target email anywhere in the assistant's account
        query = f'"{target_email}"'
        results = service.users().messages().list(userId="me", q=query).execute()
        
        messages = results.get("messages", [])
        if not messages:
            return False
            
        # Verify if any of these messages are NOT sent by us
        for m in messages:
            msg = service.users().messages().get(userId="me", id=m["id"]).execute()
            headers = msg.get("payload", {}).get("headers", [])
            from_header = next((h["value"] for h in headers if h["name"].lower() == "from"), "")
            if "sriram.r.b.6.assistant@gmail.com" not in from_header.lower():
                logger.info(f"General search found a reply/mention from {from_header}")
                return True
        return False
    except Exception as e:
        logger.error(f"Error in general assistant search: {e}")
        return False
def upload_to_approval_sheet(state: dict) -> str:
    """Uploads the 3-part sequence to Google Sheets."""
    sheets_id = os.environ.get("GOOGLE_SHEETS_ID")
    creds_file = os.environ.get("GOOGLE_SHEETS_CREDS_FILE")
    if not sheets_id or not creds_file: return "Error: Credentials missing."
    try:
        scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
        creds = ServiceAccountCredentials.from_json_keyfile_name(creds_file, scope)
        client = gspread.authorize(creds)
        spreadsheet = client.open_by_key(sheets_id)
        worksheet = spreadsheet.get_worksheet(2)
        
        if not worksheet.get_all_values():
            worksheet.append_row(["Company", "Target Name", "Target Email", "Draft Email", "E-NEEDS", "STEEKQ", "Status", "Timestamp", "Thread ID", "Message ID", "Draft F1", "Status F1", "Timestamp F1", "Draft F2", "Status F2", "Timestamp F2"])
        
        # Prepare row data
        row = [
            str(state.get("company_name") or ""),
            str(state.get("target_name") or ""),
            str(state.get("target_email") or ""),
            str(state.get("draft_email") or ""),
            str(state.get("identified_eneeds") or ""),
            str(state.get("mapped_steekq") or ""),
            "PENDING",
            time.strftime("%Y-%m-%d %H:%M:%S"),
            "", # Thread ID
            "", # Message ID
            str(state.get("draft_f1") or ""),
            "", # Status F1
            "", # Timestamp F1
            str(state.get("draft_f2") or ""),
            "", # Status F2
            ""  # Timestamp F2
        ]
        worksheet.append_row(row)
        logger.info(f"Uploaded draft for {state.get('target_name')} to {worksheet.title}")
        return f"SUCCESS: Uploaded to '{worksheet.title}'."
    except Exception as e:
        logger.error(f"Error uploading to sheet: {e}")
        return f"Error: {e}"

def process_approved_emails() -> None:
    """Dispatcher state machine with reply checks."""
    logger.info("Starting dispatcher pass...")
    sheets_id = os.environ.get("GOOGLE_SHEETS_ID")
    creds_file = os.environ.get("GOOGLE_SHEETS_CREDS_FILE")
    if not sheets_id or not creds_file: 
        logger.error("Sheets ID or Credentials missing.")
        return
    try:
        scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
        creds = ServiceAccountCredentials.from_json_keyfile_name(creds_file, scope)
        client = gspread.authorize(creds)
        spreadsheet = client.open_by_key(sheets_id)
        worksheet = spreadsheet.get_worksheet(2)
        rows = worksheet.get_all_records()
        
        for i, row in enumerate(rows):
            r_idx = i + 2
            status = row.get("Status")
            thread_id = str(row.get("Thread ID", ""))
            target_email = row.get("Target Email")
            company = row.get("Company")
            
            logger.info(f"Processing Row {r_idx}: {target_email} ({status})")
            
            # 1. Check for replies first if we've sent anything
            if status in ["SENT", "SENT_F1"] and thread_id:
                logger.debug(f"Checking for replies to thread {thread_id}")
                # Check Assistant email (Gmail API - Thread Specific)
                if check_for_replies(thread_id, "sriram.r.b.6.assistant@gmail.com"):
                    logger.info(f"Reply found via API thread for {target_email}. Updating status.")
                    worksheet.update_cell(r_idx, 7, "REPLIED")
                    status = "REPLIED"
                
                # Check Assistant email (Gmail API - General Search)
                if status != "REPLIED" and check_assistant_general_search(target_email):
                    logger.info(f"Reply found via API general search for {target_email}. Updating status.")
                    worksheet.update_cell(r_idx, 7, "REPLIED")
                    status = "REPLIED"

                # Check Main email (IMAP)
                if status != "REPLIED" and check_main_email_imap(target_email, row.get("Target Name", "")):
                    logger.info(f"Reply found via IMAP for {target_email}. Updating status.")
                    worksheet.update_cell(r_idx, 7, "REPLIED")
                    status = "REPLIED"
                
                if status == "REPLIED":
                    continue

            # Phase 1: Initial Send
            if status == "APPROVED":
                logger.info(f"Sending initial email to {target_email}")
                res = send_email_rest(target_email, f"AI Workflow for {company}", row.get("Draft Email"))
                if res["status"] == "SUCCESS":
                    worksheet.update_cell(r_idx, 7, "SENT")
                    worksheet.update_cell(r_idx, 8, time.strftime("%Y-%m-%d %H:%M:%S"))
                    worksheet.update_cell(r_idx, 9, res["threadId"])
                    worksheet.update_cell(r_idx, 10, res["id"])
                    logger.info(f"Initial email sent to {target_email}")

            # Phase 2: Follow-up 1
            elif status == "SENT" and not row.get("Status F1"):
                ts_str = row.get("Timestamp")
                logger.debug(f"Checking F1 for {target_email}. Sent at {ts_str}")
                ts = time.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                if (time.time() - time.mktime(ts)) >= 172800: # 48 hours
                    logger.info(f"Sending F1 to {target_email} in thread {thread_id}")
                    res = send_email_rest(target_email, f"AI Workflow for {company}", row.get("Draft F1"), thread_id=thread_id, in_reply_to=row.get("Message ID"))
                    if res["status"] == "SUCCESS":
                        worksheet.update_cell(r_idx, 12, "SENT_F1")
                        worksheet.update_cell(r_idx, 13, time.strftime("%Y-%m-%d %H:%M:%S"))
                        worksheet.update_cell(r_idx, 7, "SENT_F1")
                        logger.info(f"F1 sent to {target_email}")
                else:
                    wait_time = (172800 - (time.time() - time.mktime(ts))) / 3600
                    logger.debug(f"Too early for F1. Wait {wait_time:.1f} hours.")

            # Phase 3: Follow-up 2
            elif status == "SENT_F1" and not row.get("Status F2"):
                ts_str = row.get("Timestamp F1")
                logger.debug(f"Checking F2 for {target_email}. Sent at {ts_str}")
                ts = time.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                if (time.time() - time.mktime(ts)) >= 172800: # 48 hours
                    logger.info(f"Sending F2 to {target_email} in thread {thread_id}")
                    res = send_email_rest(target_email, f"AI Workflow for {company}", row.get("Draft F2"), thread_id=thread_id, in_reply_to=row.get("Message ID"))
                    if res["status"] == "SUCCESS":
                        worksheet.update_cell(r_idx, 15, "SENT_F2")
                        worksheet.update_cell(r_idx, 16, time.strftime("%Y-%m-%d %H:%M:%S"))
                        worksheet.update_cell(r_idx, 7, "COMPLETED")
                        logger.info(f"F2 sent to {target_email}")
    except Exception as e:
        logger.error(f"Dispatcher Error: {e}")
    except Exception as e:
        logger.error(f"Dispatcher Error: {e}")
