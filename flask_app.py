import os
import re
import uuid
from datetime import datetime
from io import BytesIO
from werkzeug.utils import secure_filename

import pandas as pd
from flask import (
    Flask,
    abort,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)


# ------------------------------------------------------------
# Flask configuration
# ------------------------------------------------------------

app = Flask(__name__)

# Flask uses this key to sign the browser's session cookie.
# For local use, a temporary key is generated if none is configured.
app.secret_key = os.getenv("FLASK_SECRET_KEY") or os.urandom(32)


# ------------------------------------------------------------
# Chat and table settings
# ------------------------------------------------------------

PAGE_SIZE = 20          # Number of records visible on one page.
BROWSE_LIMIT = 20_000   # Maximum records a user can browse per result table.
MAX_MESSAGES = 50       # Maximum individual messages kept in each chat.

# The browser cookie holds only the chat ID.
# The actual messages and result DataFrames stay in this Flask process.
chat_sessions = {}


# ------------------------------------------------------------
# Chat helpers
# ------------------------------------------------------------

def now() -> str:
    """Return the time shown beside a chat message."""
    return datetime.now().strftime("%I:%M %p")


def get_messages():
    """Get the current browser's chat history, creating it when needed."""
    chat_id = session.get("chat_id")

    if not chat_id:
        chat_id = uuid.uuid4().hex
        session["chat_id"] = chat_id

    return chat_sessions.setdefault(chat_id, [])


def add_message(messages, message):
    """Add a message and discard old messages beyond the history limit."""
    messages.append(message)

    # Each assistant message owns its tables. Removing the message also
    # removes those tables from this chat's available results.
    del messages[:-MAX_MESSAGES]


# ------------------------------------------------------------
# Result table helpers
# ------------------------------------------------------------

# These labels are shared by the browser and CSV export. The graph keeps
# its original column names so calculations can still find their inputs.
COLUMN_LABELS = {
    "share_of_total_pct": "Share of Total",
    "total_revenue": "Revenue",
    "retailer_revenue": "Revenue",
    "total_sales_quantity": "Total Quantity",
    "country_name": "Country",
}


def column_key(column):
    """Treat underscores, spaces and capitalization consistently."""
    return re.sub(r"[\s_]+", "_", str(column).strip()).casefold()


def display_label(column):
    """Convert SQL names such as RETAILER_NAME into readable headings."""
    key = column_key(column)
    if key in COLUMN_LABELS:
        return COLUMN_LABELS[key]
    words = key.split("_")
    return " ".join(word.upper() if word in {"id", "sku", "url", "iso"}
                    else word.capitalize() for word in words)


def prepare_columns(df):
    """Order a display copy once, before pagination and downloads."""
    visible = []
    for position, column in enumerate(df.columns):
        key = column_key(column)
        if str(column).strip().casefold() == "__share_denominator":
            continue
        label = display_label(column)
        # Use the label as a tie-breaker within each group. This keeps
        # the layout stable when SQL returns columns in a different order.
        if key == "rank":
            group = 0
        elif key.endswith(("_key", "_id", "_code")) or key in {"key", "id", "code"}:
            group = 1
        elif set(key.split("_")) & {"pct", "percent", "percentage", "share", "ratio", "margin", "rate", "growth", "deviation"}:
            group = 4
        elif key.endswith(("_name", "_type", "_year", "_month")) or key in {"year", "month", "quarter"}:
            group = 2
        elif pd.api.types.is_numeric_dtype(df.dtypes.iloc[position]) or key.endswith(
            ("revenue", "quantity", "_amount", "_price", "_count")
        ):
            group = 3
        else:
            group = 2
        visible.append((group, label, key, position))

    positions = []
    headers = []
    used = set()
    for _, label, key, position in sorted(visible):
        # Keep distinct fields accessible if two aliases share a label.
        base = label if label not in used else key.replace("_", " ").title()
        header = base
        suffix = 2
        while header in used:
            header = f"{base} ({suffix})"
            suffix += 1
        used.add(header)
        headers.append(header)
        positions.append(position)
    return df.iloc[:, positions].copy(), headers


def format_result_cell(column, value):
    """Format one browser cell while keeping the saved numeric value intact."""
    if pd.isna(value):
        return ""

    key = column_key(column)
    if key == "share_of_total_pct":
        if 0 < value < 0.01:
            return "<0.01%"
        if -0.01 < value < 0:
            return ">-0.01%"
        return f"{value:,.2f}%"

    if pd.api.types.is_number(value):
        if key == "revenue" or key.endswith("_revenue"):
            return f"{value:,.2f}"
        if key == "quantity" or key.endswith("_quantity"):
            return f"{value:,}"

    return str(value)


def make_table(title, df):
    """Attach a completed DataFrame to an answer and prepare its first page."""

    # Flask uses this view for pagination and CSV export.
    # The graph's original DataFrame still contains the denominator.
    df, headers = prepare_columns(df)

    row_count = len(df)
    browse_count = min(row_count, BROWSE_LIMIT)

    table = {
        "id": uuid.uuid4().hex,
        "title": title,
        "df": df,
        "columns": headers,
        "row_count": row_count,
        "browse_count": browse_count,
        "page_count": (browse_count + PAGE_SIZE - 1) // PAGE_SIZE,
        # Allow CSV downloads for every non-empty result table.
        "can_export": row_count > 0,
    }

    # The first page is included in the initial HTML. Later pages are
    # requested from Flask only when the user clicks Previous or Next.
    table["first_page"] = page_data(table, 1)
    return table


def page_data(table, page):
    """Read one page from the saved result and prepare it for the browser."""
    start = (page - 1) * PAGE_SIZE
    stop = min(start + PAGE_SIZE, table["browse_count"])

    # iloc slices by row position, even when Pandas kept an old index
    # after sorting or filtering the result.
    frame = table["df"].iloc[start:stop]


    return {
        "page": page,
        "first_row": start + 1 if len(frame) else 0,
        "last_row": stop,
        "rows": [
            [
                format_result_cell(column, value)
                for column, value in zip(frame.columns, row)
            ]
            for row in frame.itertuples(index=False, name=None)
        ],
    }


def result_tables(result):
    """Choose the final tables that belong to the user's answer."""
    if result.get("error"):
        return []

    # Use the titles and completed DataFrames supplied by the graph.
    final_tables = result.get("final_tables") or []

    if final_tables:
        return [
            make_table(table["title"], table["df"])
            for table in final_tables
        ]

    analysis_df = result.get("analysis_result")
    processed_df = result.get("python_result")
    sql_df = result.get("sql_result")

    # When analysis produced a table, that is the most recent result.
    # Otherwise use the Pandas result, or SQL for a SQL-only answer.
    # An empty DataFrame is still a valid result with zero matching rows.
    final_df = next(
        (
            frame for frame in (analysis_df, processed_df, sql_df)
            if isinstance(frame, pd.DataFrame)
        ),
        None,
    )

    if final_df is None:
        return []

    # Optional two-table path from the earlier planner change.
    # Its contract is that SQL contains the COMPLETE calculated breakdown
    # and the final DataFrame contains its requested shortlist.
    # Ordinary top-N questions should leave shortlist_size unset.
    shortlist_size = result.get("shortlist_size")
    if (
        type(shortlist_size) is int
        and shortlist_size > 0
        and isinstance(sql_df, pd.DataFrame)
        and final_df is not sql_df
        and len(final_df) == min(shortlist_size, len(sql_df))
        and len(sql_df) > len(final_df)
    ):
        return [
            make_table(f"Top {shortlist_size}", final_df),
            make_table("Full breakdown", sql_df),
        ]

    # Use the title generated for this question by the existing planner call.
    requested_tables = result.get("requested_tables") or []
    title = requested_tables[0].get("title") if len(requested_tables) == 1 else None

    # Older results may have no planner title. Use the question as a fallback.
    if not title:
        title = result.get("question") or "Query result"

    return [make_table(title, final_df)]


def get_owned_table(table_id):
    """Find a table only within the current browser session's chat."""
    chat_id = session.get("chat_id")

    for message in chat_sessions.get(chat_id, []):
        for table in message.get("tables", []):
            if table["id"] == table_id:
                return table

    # This also covers expired tables and tables removed by New Chat.
    abort(404)


# ------------------------------------------------------------
# Home route — display the chat or process a new question
# ------------------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def home():
    messages = get_messages()

    if request.method == "GET":
        return render_template("index.html", messages=messages)

    question = request.form.get("question", "").strip()

    partial = request.headers.get("X-Chat-Request") == "turn"
    if partial and (not question or len(question) > 2000):
        return jsonify(error="Enter a question of up to 2000 characters."), 400

    if not question:
        return redirect(url_for("home"))

    if len(question) > 2000:
        add_message(messages, {
            "role": "assistant",
            "timestamp": now(),
            "content": "Your question is too long. Please limit it to 2000 characters.",
            "tables": [],
        })
        return redirect(url_for("home"))

    user_message = {
        "role": "user",
        "timestamp": now(),
        "content": question,
    }

    try:
        # Import on submission so opening the chat page does not initialize
        # the model. This is the only route that runs the analytics workflow.
        from graph_runner import run_question

        result = run_question(question)

        answer = {
            "role": "assistant",
            "timestamp": now(),
            "content": result.get("final_response", ""),
            "sql_query": result.get("sql_query", ""),
            "tables": result_tables(result),
            "request_mode": result.get("request_mode", ""),
            "analysis_required": result.get("analysis_required", False),
            # Execution history for this specific answer.
            "trace": result.get("trace"),
            "error": result.get("error"),
        }

    except Exception:
        # Record the detailed exception in the Flask console.
        app.logger.exception("Unable to process the analytics question")

        answer = {
            "role": "assistant",
            "timestamp": now(),
            "content": (
                "Unable to process your question. "
                "Please check the Flask console for details."
            ),
            "tables": [],
        }

    turn = [user_message, answer]
    if partial:
        html = render_template("_messages.html", messages=turn)

    for message in turn:
        add_message(messages, message)

    if partial:
        return jsonify(html=html, history_limit=MAX_MESSAGES)

    # Redirect after POST so refreshing the page does not rerun the question.
    return redirect(url_for("home"))


# ------------------------------------------------------------
# Pagination route — return one page of an existing result
# ------------------------------------------------------------

@app.get("/results/<table_id>/page")
def result_page(table_id):
    table = get_owned_table(table_id)
    page = request.args.get("page", default=1, type=int)

    # An empty table has an empty first page. Requests beyond the
    # browsable range must never expose rows past the 20,000-row limit.
    if page < 1 or page > max(1, table["page_count"]):
        abort(404)

    response = jsonify(page_data(table, page))
    response.cache_control.no_store = True
    return response


# ------------------------------------------------------------
# CSV route — download the complete final result table
# ------------------------------------------------------------

@app.get("/results/<table_id>/csv")
def result_csv(table_id):
    """
    Download the complete result table as a CSV file.

    Each result table has its own unique ID and belongs
    to the current browser's chat session.
    """

    # Retrieve the result table belonging to the current session.
    table = get_owned_table(table_id)

    # Prevent downloads for empty result tables.
    if not table["can_export"]:
        abort(404)

    # Generate a valid filename using the result table title.
    # Example: Top 5 retailers becomes Top_5_retailers.csv.
    filename = secure_filename(table["title"])[:120] or "results"

    # Create an in-memory file for CSV generation.
    buffer = BytesIO()

    # Export the complete DataFrame, including records
    # beyond the pagination browsing limit.
    # UTF-8 with BOM helps Excel display special characters.
    table["df"].to_csv(
        buffer,
        index=False,
        # Use the same headers as the screen and retain numeric precision.
        header=table["columns"],
        encoding="utf-8-sig"
    )

    # Move the file pointer back to the beginning.
    buffer.seek(0)

    # Send the CSV file to the browser for downloading.
    response = send_file(
        buffer,
        as_attachment=True,
        download_name=f"{filename}.csv",
        mimetype="text/csv",
    )

    # Prevent the browser from caching private result data.
    response.cache_control.no_store = True

    return response

# ------------------------------------------------------------
# New Chat route — clear this chat and its saved result tables
# ------------------------------------------------------------

@app.post("/new-chat")
def new_chat():
    chat_id = session.pop("chat_id", None)

    if chat_id:
        chat_sessions.pop(chat_id, None)

    return redirect(url_for("home"))


# ------------------------------------------------------------
# Local entry point — start Flask on this computer
# ------------------------------------------------------------

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, use_reloader=False)
