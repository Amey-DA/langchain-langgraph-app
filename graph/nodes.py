import re
import ast
import json
import math
from contextlib import closing
from decimal import Decimal

import pandas as pd

from app import llm, get_relevant_schema, get_sql_connection, BUSINESS_RULES_TEXT, VALUE_HINTS
from langchain_core.messages import HumanMessage, SystemMessage
from app import run_python_on_dataframe
from llm_tracking import invoke_tracked, trace_step

def extract_code(raw: str) -> str:
    """
    Return only the code from an LLM reply.
 
    Handles: a fenced block anywhere in the reply (even with prose before it,
    e.g. "Here's the code:" which causes 'unterminated string literal'),
    fences without a language tag, and replies with no fences at all.
    """
    text = (raw or "").strip()
 
    match = re.search(
        r"```(?:python|py|sql|tsql)?[ \t]*\r?\n(.*?)```",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    if match:
        return match.group(1).strip()
 
    # Unclosed fence: ```python\ncode...
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*[ \t]*\r?\n", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
 
    return text.strip()

def validate_python(code: str) -> None:
    """Raise ValueError with a readable message if the code cannot be parsed."""
    try:
        ast.parse(code)
    except SyntaxError as e:
        first_line = code.splitlines()[0] if code else ""
        raise ValueError(
            f"Generated code is not valid Python: {e.msg} (line {e.lineno}). "
            f"First line was: {first_line!r}. "
            f"Return ONLY executable Python code with no explanation."
        )

# Tell the existing planner how to describe the tables the user wants.
# This applies across entities, measures, filters, and ranking questions.
OUTPUT_PLAN_INSTRUCTIONS = """
Keep the existing SQL and planning fields. Add requested_tables to the
same JSON object. Its value must be a list with one entry per final table.

Each entry has these fields:
- title: a short heading that describes the finished table. For a ranked
  shortlist, include the direction, requested count, entity, and the
  measure as the user understands it. For example: "Top 5 retailers by
  share of total revenue" or "Bottom 3 products by units sold".
- description: what one row represents and which values it contains.
  Include relevant filters, units, and the denominator for percentages.
  Describe the finished table in business terms.
- ranking: null for an unranked table.

  For a ranked table, return an object containing these fields:

  - direction: "top" or "bottom".

  - metric: the exact numeric column name in the final DataFrame
    containing the measure used for ranking.

  - limit: the requested number of results, or null when unspecified.

  - key_column: the exact column name that uniquely identifies
    each ranked entity.

  - name_column: the exact column name containing the entity's
    readable business name.

  - grouped: true when ranking separately within each group.
    Otherwise false.

  - additive: true only when the measure can safely be summed
    across distinct, non-overlapping entities.
    Revenue and sales quantity are normally additive.
    Averages, percentages, ratios, margins and overlapping
    distinct counts are not additive.

  For percentage contribution rankings, metric must identify
  the original measure used as the numerator, such as revenue
  or total_quantity.

  Preserve the key_column, name_column, metric and rank columns
  in the final ranked DataFrame.

  When a category has no separate unique key, its category name
  may serve as both key_column and name_column if it uniquely
  identifies each result.

  Use the exact column aliases that will be available in the
  final result.

  Apply these rules to every entity and measure.

Choose the tables by identifying what the user wants to inspect:

1. A full breakdown and a shortlist are two outputs.
   When the user asks to calculate or show a measure for every member of
   a group, then separately asks to identify the top or bottom members,
   create TWO entries. The first describes the complete breakdown and
   retains every member in scope. The second describes the ranked
   shortlist and carries the requested limit. Both show the requested
   measure. The shortlist keeps the values calculated for the full group.

2. An explicit display limit determines the final table.
   When the user says "show only the top N" or "show only the bottom N",
   create exactly one requested_tables entry for that ranked shortlist.
   Its ranking must contain direction, metric, and limit. Its title must
   name the direction, count, entity, and displayed measure.

   Describe what a user will see after SQL and Pandas finish. For example,
   if SQL retrieves every retailer so Pandas can calculate percentages,
   but the user asks to see only five, the table description should say
   "One row per selected retailer, with rank, revenue, and share of total
   revenue across all retailers in scope."

   Before returning the JSON, check that the title, description, and
   ranking all describe the same displayed rows. A description that
   promises a top-N selection must have matching ranking metadata.

3. Measures at the same level belong together.
   If the user requests several measures for the same entities, put them
   in one table. If the user requests separate summaries at different
   levels, such as one by month and another by product line, give each
   summary its own entry. A breakdown by month AND product line together
   is one table with one row per month and product-line combination.

Examples:
- "For every retailer, calculate its percentage contribution to total
  revenue, then identify the top 5 contributors."
  TWO entries: every retailer with revenue and share of total revenue;
  the top 5 retailers with rank, revenue, and the same share.
- "Which 5 retailers contribute the most to total revenue, and what
  percentage does each contribute?"
  ONE entry: the top 5 retailers with rank, revenue, and share of total
  revenue across all retailers in scope.
- "Calculate every product's share of units sold, but show only the
  bottom 3."
  ONE entry: the bottom 3 products with their shares.
- "Show revenue and units sold for each product."
  ONE entry: one row per product with both measures.

Follow any display order the user requests. Otherwise use the order in
which the user asks for the outputs.

Plan SQL so the returned data supports every entry. Apply the requested
filters and preserve the records needed for each calculation. For a
full breakdown plus a shortlist, keep the complete breakdown available.
For a shortlist-only percentage question, compute the denominator over
the intended group before limiting the result.

Return valid JSON only.
"""

SHARE_OF_TOTAL_RULES = """
For a requested percentage contribution to one overall total:

- Apply the user's filters first. Calculate the denominator across the
  full eligible group before selecting a top or bottom shortlist.
- Name the percentage column share_of_total_pct. Store it on the 0–100
  scale: 100.0 * measure / denominator. For example, store 1.55 for
  a 1.55% share. If the denominator is zero, return a null percentage.
- Include the exact denominator used in a column named
  __share_denominator. This internal column may repeat on every row.
- Keep both columns in the final output, including any shortlist derived
  from the full breakdown. Preserve precision for display formatting.
- These two names apply to a share of one overall total. For questions
  with a separate denominator per group, label the group-specific
  percentages separately.
- For a ranked share-of-total result, include the entity's unique key
  in the final output alongside its display name. In SQL, include the
  key in the outermost SELECT. In Pandas, retain it when selecting the
  final DataFrame columns. For retailer rankings, keep RETAILER_KEY
  alongside RETAILER_NAME.
"""

def generate_sql_plan(
    question: str,
    previous_query: str = "",
    previous_error: str | None = None,
) -> tuple[str, bool, str]:
    """Classify the request and generate its SQL in one model call."""

    schema = get_relevant_schema(question)

    system_prompt = f"""
You plan analytics requests for the GoSales SQL Server database.

Return one valid JSON object with exactly these four fields:

- request_mode: either "full_results" or "analysis"
- analysis_required: a JSON boolean, true or false
- sql_query: a string containing the SQL or an unsupported-data reason
- requested_tables: a list describing the final tables to display,
  following the output planning instructions below

Return only JSON. Do not use Markdown fences or explanatory prose.

REQUEST PLANNING

1. Use request_mode="full_results" and analysis_required=false for:
   - Listing records.
   - Showing grouped totals, such as revenue by product line.
   - A straightforward top N by one measure, such as the top 5 retailers by revenue. Use TOP and ORDER BY in SQL for this case.
   - A single ranked table with percentage contribution can also use this path when SQL can compute the full denominator before limiting the rows.

2. Use request_mode="analysis" and analysis_required=false for a scalar
   answer SQL can provide directly, such as total sales quantity or a count.

3. Choose the execution path based on the requested output.

   For a single top-N or bottom-N table with a share of an overall total,
   prefer request_mode="full_results" and analysis_required=false when
   SQL can calculate the result. Aggregate all eligible entities, compute
   the denominator across that full group, assign ranks, and only then
   select the requested N rows.

   Use request_mode="analysis" and analysis_required=true when additional
   Pandas processing is needed. This includes a request for both a full
   calculated breakdown and a separate ranked shortlist. For that case,
   return the full eligible breakdown from SQL.

4. When analysis_required=true, return all eligible rows at the grain the
   question needs, with the measures Pandas will use. Apply the user's
   filters in SQL. Leave the ranking, percentages, and top-N selection
   to Pandas.

   Example: For "calculate each retailer's percentage contribution and
   identify the top 5", return revenue for EVERY eligible retailer.
   Pandas needs the full denominator before selecting the top five.

SQL RULES

- Generate one read-only T-SQL SELECT statement. A CTE starting with
  WITH is allowed.
- Use only the tables, columns, and relationships in the supplied schema.
- Copy column names exactly. Never invent columns or use SQL comments.
- Use the business definitions below to calculate measures.
- When SQL returns a final ranked list, include an explicit rank column.
  For an exact top or bottom N, aggregate the requested measure first,
  then use ROW_NUMBER() to assign ranks. Order by the measure descending
  for top N or ascending for bottom N. Use the entity's unique key as a
  stable tie-breaker, and return the final list in rank order.
- When grouping named entities, use their unique key and display name
  when both are available. Two retailers can share a display name.
- If the user requests tied ranks or rankings within groups, use the
  requested tie behavior or group scope.
- If SQL calculates a share of total, calculate the denominator across
  all eligible entities after applying the user's filters and before
  selecting the shortlist.
- When Pandas will produce the ranking, return all eligible entities
  and measures it needs. Pandas will add the rank and select the shortlist.

GOSALES BUSINESS RULES

- Retailer's home country: join DM_RETAILER.RETAILER_COUNTRY_CODE to
  DM_COUNTRY.COUNTRY_CODE. A fact table is unnecessary for this lookup.
- Country where a sale happened: join FCT_SALES.RETAILER_SITE_KEY to
  DM_RETAILER_SITE.RETAILER_SITE_KEY, then join
  DM_RETAILER_SITE.RETAILER_SITE_COUNTRY_CODE to DM_COUNTRY.COUNTRY_CODE.
- Never join FCT_SALES.RETAILER_KEY to DM_COUNTRY.
- Use DM_COUNTRY.COUNTRY for country names and DM_COUNTRY.REGION for
  regions. COUNTRY_NAME does not exist.
- Use ORDER_DAY_KEY when joining to DM_DATE unless the question asks
  about ship date or close date.
- Identify a retailer site using RETAILER_SITE_CODE and RETAILER_SITE_CITY.
  RETAILER_SITE_CONTACT_NAME identifies a person. When showing sites with
  sales, join DM_RETAILER through FCT_SALES.RETAILER_KEY for retailer names.
- SALES, SALES_AMOUNT, REVENUE, AMOUNT, TOTAL_SALES, PRICE, and COST are
  not source columns. Calculate supported measures and give them aliases.
- When listing entities and reporting how many types or categories they
  represent, include the category column needed for the distinct count.

MEASURE DEFINITIONS

{BUSINESS_RULES_TEXT}

- Use measures as defined above.
- When a required measure is unavailable and the user supplied no
  assumption, set sql_query to "UNSUPPORTED: <specific reason>".
  Keep that string inside the JSON object.
- If the user supplies an assumption, use that exact value.
- Never invent a cost, tax rate, discount, or placeholder.
- Ranking, percentages, and averages are supported when their underlying
  measures exist.

TERMINOLOGY

- "Customer" means retailer in DM_RETAILER.
- "Purchases" and "spend" mean revenue unless quantity is specified.
- "Sales", "sales amount", and "total sales" mean revenue.
- "Units sold" and "volume" mean quantity.

KNOWN VALUES FOR FILTERS

{VALUE_HINTS}

DATABASE SCHEMA

{schema}

If a previous attempt failed, use the supplied error to correct the plan.
"""

    user_input = {"question": question}

    if previous_error:
        user_input["previous_query"] = previous_query
        user_input["previous_error"] = previous_error

    response = invoke_tracked(
        "plan_sql",
        llm,
        [
            SystemMessage(
                content=system_prompt + "\n\n" + OUTPUT_PLAN_INSTRUCTIONS
                + "\n\n" + SHARE_OF_TOTAL_RULES
            ),
            HumanMessage(content=json.dumps(user_input)),
        ],
    )

    plan = json.loads(response.content)

    # Check the response type before reading fields with .get().
    if not isinstance(plan, dict):
        raise ValueError("Return a JSON object containing the SQL plan.")

    # A missing field should trigger the existing retry instead of
    # silently passing an empty table plan to the next node.
    requested_tables = plan.get("requested_tables")
    if not isinstance(requested_tables, list):
        raise ValueError("requested_tables must be a JSON list.")

    print("[REQUESTED TABLES]", json.dumps(requested_tables, indent=2))

    if not isinstance(plan, dict):
        raise ValueError("Return a JSON object containing the SQL plan.")

    request_mode = plan.get("request_mode")
    analysis_required = plan.get("analysis_required")
    sql_query = plan.get("sql_query")

    if request_mode not in ("analysis", "full_results"):
        raise ValueError("request_mode must be 'analysis' or 'full_results'.")

    if type(analysis_required) is not bool:
        raise ValueError("analysis_required must be a JSON boolean.")

    if analysis_required and request_mode != "analysis":
        raise ValueError("Use analysis mode when analysis_required is true.")

    if not isinstance(sql_query, str) or not sql_query.strip():
        raise ValueError("sql_query must be a nonempty string.")

    return request_mode, analysis_required, sql_query.strip(), requested_tables

def execute_sql_query(query: str) -> pd.DataFrame:
    """
    Validate and execute a read-only SQL query.
    Return the retrieved records as a DataFrame.
    """

    cleaned = query.strip()

    # 1. Allow only SELECT queries
    if not re.match(r"(?is)^(SELECT|WITH)\b", cleaned):
        raise ValueError("Only SELECT queries are allowed.")

    # 2. Remove one trailing semicolon
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].rstrip()

    # 3. Block multiple SQL statements
    if ";" in cleaned:
        raise ValueError("Only one SQL statement is allowed.")

    # 4. Block SQL comments
    if "--" in cleaned or "/*" in cleaned or "*/" in cleaned:
        raise ValueError("SQL comments are not allowed.")

    # 5. Block restricted SQL operations
    forbidden = re.compile(
        r"(?i)\b(INSERT|UPDATE|DELETE|MERGE|DROP|ALTER|CREATE|TRUNCATE|"
        r"EXEC|EXECUTE|GRANT|REVOKE|DENY|BACKUP|RESTORE|DBCC|"
        r"INTO|OPENROWSET|OPENDATASOURCE)\b"
    )

    if forbidden.search(cleaned):
        raise ValueError("The query contains a disallowed SQL operation.")

    if re.search(r"\*\s*0(?:\.0+)?(?![\d.])", cleaned):
        raise ValueError(
            "The query multiplies by a constant 0, which is not a real "
            "calculation. Use only real columns. If the data needed does "
            "not exist, reply with: UNSUPPORTED: <reason>"
        )

    # 6. Execute the validated query
    with closing(get_sql_connection()) as connection:
        with closing(connection.cursor()) as cursor:
            cursor.execute(cleaned)

            if cursor.description is None:
                raise ValueError("The query returned no result set.")

            columns = [column[0] for column in cursor.description]

            MAX_ROWS = 50000

            rows = cursor.fetchmany(MAX_ROWS + 1)

            if len(rows) > MAX_ROWS:
                raise ValueError(
                    f"The query returned more than {MAX_ROWS} rows. Please narrow the question."
                )
            
            df = pd.DataFrame.from_records(rows, columns=columns)

    # 7. Convert Decimal columns to numeric values
    for column in df.columns:
        if df[column].map(lambda value: isinstance(value, Decimal)).any():
            df[column] = pd.to_numeric(df[column], errors="coerce")

    return df

def clean_sql_query(query: str) -> str:
    """Remove Markdown fences and surrounding text from generated SQL."""
    return extract_code(query)

@trace_step("SQL")
def sql_node(state: dict) -> dict:
    """Generate a plan, execute validated SQL, and update the graph state."""

    question = state["question"]
    last_query = ""
    last_error = None

    for attempt in range(1, 4):
        query = ""

        try:
            request_mode, analysis_required, query, requested_tables = generate_sql_plan(
                question=question,
                previous_query=last_query,
                previous_error=last_error,
            )

            print(
                f"\n[PLAN] mode={request_mode}, "
                f"analysis_required={analysis_required}"
            )

            if query.upper().startswith("UNSUPPORTED:"):
                reason = query.split(":", 1)[1].strip()
                print(f"[SQL UNSUPPORTED] {reason}")

                return {
                    "request_mode": request_mode,
                    "analysis_required": analysis_required,
                    "sql_query": "",
                    "sql_result": None,
                    "requested_tables": [],
                    "error": f"UNSUPPORTED: {reason}",
                }

            if not re.match(r"(?i)^(SELECT|WITH)\b", query):
                raise ValueError(
                    "sql_query must start with SELECT, WITH, or UNSUPPORTED:."
                )

            print(f"\n[GENERATED SQL, attempt {attempt}]")
            print(query)

            # This existing function validates the SQL before executing it.
            df = execute_sql_query(query)
            print(f"[SQL SUCCESS] Retrieved {len(df)} rows.")

            # Validate ranked results that SQL has produced directly.
            # Pandas-generated rankings are checked after processing
            # by build_ranked_facts().
            if not analysis_required and len(requested_tables) == 1:

                ranking = requested_tables[0].get("ranking")

                if isinstance(ranking, dict) and not ranking.get("grouped"):

                    required_columns = [
                        ranking.get("key_column"),
                        ranking.get("name_column"),
                        ranking.get("metric"),
                        "rank",
                    ]

                    # Ask the planner to correct incomplete metadata.
                    if not all(
                        isinstance(col, str) and col.strip()
                        for col in required_columns
                    ):
                        raise ValueError(
                            "Provide key_column, name_column and metric "
                            "for the ranked result."
                        )

                    # Check that SQL actually returned these columns.
                    missing_columns = [
                        col for col in required_columns
                        if col not in df.columns
                    ]

                    if missing_columns:
                        raise ValueError(
                            f"Missing ranked result columns: {missing_columns}. "
                            "Include them in the outermost SELECT and use "
                            "the exact aliases specified in the ranking plan."
                        )

            # Carry the table descriptions into LangGraph state so the
            # Pandas step knows which outputs the user expects.
            print(f"[SQL NODE] Passing {len(requested_tables)} requested table(s) to state.")

            return {
                "request_mode": request_mode,
                "analysis_required": analysis_required,
                "sql_query": query,
                "sql_result": df,
                "requested_tables": requested_tables,
                "error": None,
            }

        except Exception as error:
            last_query = query
            last_error = str(error)

            invalid_column = re.search(
                r"Invalid column name '([^']+)'", last_error
            )
            if invalid_column:
                column = invalid_column.group(1)
                last_error += (
                    f"\n'{column}' is not a source column. Check the schema. "
                    "If it is a SELECT alias, repeat the expression where "
                    "SQL Server requires it. If it is a measure, calculate "
                    "it using the supplied measure definitions."
                )

            print(f"[PLAN/SQL ATTEMPT {attempt} FAILED] {error}")

    return {
        "sql_query": last_query,
        "sql_result": None,
        "requested_tables": [],
        "error": f"The SQL plan failed after 3 attempts. Last error: {last_error}",
    }

def generate_python_code(
    question: str,
    df: pd.DataFrame,
    request_mode: str,
    previous_error: str | None = None,
    requested_tables: list[dict] | None = None,
) -> str:
    """
    Generate Pandas code based on the user's question
    and the SQL query result.
    """

    columns = list(df.columns)
    data_types = df.dtypes.astype(str).to_dict()
    sample_data = df.head(5).to_dict(orient="records")

    system_prompt = f"""
You are an expert Python and Pandas data analyst.

Your task is to process the SQL result DataFrame
according to the user's requirement.

IMPORTANT:
The SQL query has already executed.
The result is available as a DataFrame named df.

RULES:

1. Pandas is already imported as pd.
2. Do not import any libraries.
3. Do not access files, databases, or networks.
4. Do not use print statements.
5. Assign the final DataFrame to a variable named result.
6. Result must always be a Pandas DataFrame.
7. Return only executable Python code.
8. Do not include Markdown code fences.
9. Use the complete DataFrame, not just the sample.
10. Do not invent business rules or numerical thresholds.
11. Respect explicitly provided numerical thresholds.
12. Examine existing columns before performing transformations.
13. Reuse calculations and flags already present in df.
14. Do not unnecessarily repeat SQL calculations.
15. Do not modify the original df unnecessarily.
16. Use df.copy() when additional transformations are needed.
17. Your entire reply must be executable Python. The first character of your reply must be code. No sentences, no explanation, no markdown.
18. The SQL query has already applied every filter, grouping, sorting and
    join requested in the question. Never filter rows again by a value from
    the question (such as a country or product name). If no additional
    calculation is needed, use: result = df.copy()
19. For a question that asks ONLY "how many" or for a count, return a small
    summary DataFrame (one row per category with its count, or one row for a
    single number). If the question also asks to show or list the rows, keep
    the rows and do not replace them with counts. Never add a column that
    holds the same value in every row.
    
REQUEST MODE: {request_mode}

MODE-SPECIFIC INSTRUCTIONS:

For full_results mode:
- Preserve all records and columns by default.
- Perform only transformations explicitly required
  by the user's question.
- Do not perform unnecessary additional analysis.

For analysis mode:
- Perform the specific analytical operation requested.
- Reuse existing calculated columns wherever possible.
- Do not repeat transformations already completed by SQL.
- Return the DataFrame containing the required results.

DATAFRAME INFORMATION:

Columns: {columns}
Data types: {data_types}
Total rows: {len(df)}

SAMPLE DATA (first 5 rows):

{sample_data}

PREVIOUS EXECUTION ERROR:

{previous_error if previous_error else "None. This is the first attempt."}
If an error is shown, fix that specific problem.

"""

    if requested_tables and len(requested_tables) > 1:
        system_prompt += (
            "\n\nMULTIPLE FINAL TABLES\n"
            "For this request, the following output rules override the earlier "
            "single-DataFrame rule. Assign a Python list of DataFrames to result. "
            "Return exactly one DataFrame per plan entry, in the same order. "
            "Each table must include the labels and measures requested for it. "
            "For a ranking, include an explicit rank column and the ranked values. "
            "When a shortlist comes from a full breakdown, calculate the measures "
            "and ranks once on the full breakdown, then select the requested rows. "
            "Keep the same percentages in both tables. A flag column alone does "
            "not produce a separate shortlist. For other kinds of tables, use "
            "the grouping and measures specified in each plan entry.\n\n"
            "Requested tables:\n"
            + json.dumps(requested_tables, ensure_ascii=False, indent=2)
        )

    elif requested_tables and requested_tables[0].get("ranking"):
        system_prompt += (
            "\n\nSINGLE RANKED TABLE\n"
            "Return one DataFrame assigned to result. Follow the requested "
            "ranking direction, metric, scope, and limit. Include an explicit "
            "rank column. For a percentage, preserve the requested denominator "
            "before selecting the ranked rows.\n\n"
            "Requested table:\n"
            + json.dumps(requested_tables[0], ensure_ascii=False, indent=2)
        )

    system_prompt += "\n\n" + SHARE_OF_TOTAL_RULES

    response = invoke_tracked("pandas", llm, [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question)
    ])

    code = extract_code(response.content)
    validate_python(code)
    
    return code

def generate_analysis_code(
    question: str,
    df: pd.DataFrame,
    previous_error: str | None = None
) -> str:

    columns = list(df.columns)
    data_types = df.dtypes.astype(str).to_dict()
    sample_data = df.head(20).to_dict(orient="records")

    system_prompt = f"""
You are an expert Python and Pandas data analyst.

Your task is to generate Python code to perform the
requested analysis on the complete DataFrame.

IMPORTANT:
The sample data is provided only to understand the
structure and contents of the DataFrame.
Execution will happen on the COMPLETE DataFrame.

RULES:

1. The complete dataset is available as a DataFrame named df.
2. Pandas is already imported as pd.
3. Do not import any libraries.
4. Use Pandas operations only. Do not use NumPy.
5. Do not access files, databases, or networks.
6. Do not use print statements.
7. Assign the final result to a variable named result.
8. Result MUST always be a Pandas DataFrame.
9. Wrap scalar results in a DataFrame.
10. Return only executable Python code.
11. Do not include Markdown code fences.
12. Perform calculations using the complete DataFrame.
13. Never calculate results using only the sample data.
14. Do not invent business rules, thresholds, or assumptions.
15. Always respect explicitly provided numerical thresholds.
16. Do not multiply or divide a user-provided threshold
    unless explicitly requested.
17. Examine the existing DataFrame columns before
    generating additional calculations.
18. Reuse existing calculated columns whenever they
    already satisfy the user's requirement.
19. Do not unnecessarily repeat transformations
    already performed by SQL or the previous Python Node.
20. If the requested result is already available in df,
    return the relevant existing data without
    unnecessarily recalculating it.
21. Do not modify the original df unnecessarily.
    Use df.copy() when additional transformations are needed.
22. Your entire reply must be executable Python. The first character of
    your reply must be code. No sentences, no explanation, no markdown.
23. Keep `result` small. For ranking, best, worst, top, bottom or outlier
    questions, return only the relevant rows (default 10 per group, at most
    50 rows in total) with the ranking column included, sorted sensibly.
    Never return the full df unless the user explicitly asks for all rows.
24. For "within each group" questions, use groupby().rank() and filter
    on the rank instead of returning every row.
25. Name a percentage column after the measure it is a share of, for
    example share_of_total_quantity_pct.
26. Never add a column that holds the same value in every row.
27. When retaining a share_of_total_pct result, also retain its corresponding
__share_denominator column unchanged.

ANALYSIS APPROACH:

- Understand the user's analytical requirement.
- Inspect the available columns and their data types.
- Identify calculations already completed.
- Perform only the additional analysis required.
- Ensure the final result directly answers the question.

DATAFRAME INFORMATION:

Columns: {columns}
Data types: {data_types}
Total rows: {len(df)}

SAMPLE DATA (first 20 rows):

{sample_data}

PREVIOUS EXECUTION ERROR:

{previous_error if previous_error else "No previous error. This is the first attempt."}

If a previous execution error exists, correct the
generated code to address that specific error.
"""

    response = invoke_tracked("analysis", llm, [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question)
    ])

    code = extract_code(response.content)
    validate_python(code)

    return code

@trace_step("Python")
def python_node(state: dict) -> dict:
    """
    Execute Python code using the existing sandbox.

    MODE 1: Initial Python processing using sql_result.
    MODE 2: Analysis execution using analysis_code on python_result.
    """

    try:
        # Stop if Analysis Node failed to generate code
        if state.get("error") and not state.get("analysis_code"):
            return {}

        # MODE 2: Execute analysis code
        if state.get("analysis_code"):

            df = state["python_result"]
            code = state["analysis_code"]

            if df is None:
                raise ValueError(
                    "No original processed DataFrame available for analysis."
                )

            print("\n[ANALYSIS EXECUTION]")
            print(code)

            result_df, error = run_python_on_dataframe(df, code)

            if error:
                raise RuntimeError(error)

            if not isinstance(result_df, pd.DataFrame):
                raise TypeError(
                    "Analysis execution must return a Pandas DataFrame."
                )

            print(
                f"\n[ANALYSIS SUCCESS] Generated {len(result_df)} result rows."
            )

            return {
                "analysis_result": result_df,
                "analysis_code": "",
                "error": None
            }

        # MODE 1: Initial Python processing (up to 3 attempts)
        df = state["sql_result"]

        if df is None:
            raise ValueError("No SQL result available for Python processing.")

        requested_tables = state.get("requested_tables") or []
        multiple_tables = len(requested_tables) > 1

        # A single SQL-ready result can still skip Pandas.
        # Multiple outputs need to be assembled before Flask can display them.
        if not state.get("analysis_required", False) and not multiple_tables:

            print("\n[PYTHON SKIPPED] No calculation needed: using the SQL result as is.")
            return {
                "python_code": "",
                "python_result": df.copy(),
                "error": None
            }

        last_error = None

        for attempt in range(1, 4):
            code = None

            try:
                code = generate_python_code(
                    question=state["question"],
                    df=df,
                    request_mode=state["request_mode"],
                    previous_error=last_error,
                    requested_tables=requested_tables,
                )
                print(f"\n[GENERATED PYTHON CODE, attempt {attempt}]")
                print(code)

                if multiple_tables:
                    frames, error = run_python_on_dataframe(
                        df,
                        code,
                        expected_tables=len(requested_tables),
                    )

                    if error:
                        raise RuntimeError(error)

                    final_tables = []
                    for spec, frame in zip(requested_tables, frames):
                        final_tables.append({
                            "title": spec["title"],
                            "df": frame,
                        })
                        print(f"[FINAL TABLE] {spec['title']}: {len(frame)} rows")

                    return {
                        "python_code": code,
                        # Existing downstream code reads one primary DataFrame.
                        "python_result": frames[0],
                        # Flask receives every requested output here.
                        "final_tables": final_tables,
                        "error": None,
                    }
                
                result_df, error = run_python_on_dataframe(df, code)
                if error:
                    raise RuntimeError(error)
                if not isinstance(result_df, pd.DataFrame):
                    raise TypeError("Result must be a Pandas DataFrame.")
                
                if len(result_df) > 1:
                    constant = [
                        c for c in result_df.columns
                        if c not in df.columns
                        and c != "__share_denominator"
                        and result_df[c].nunique(dropna=False) == 1
                    ]
                    if constant:
                        raise RuntimeError(
                            f"Column(s) {constant} hold the same value in every row. "
                            "Remove them and keep the original rows and columns."
                        )
                if result_df.empty and not df.empty:
                    raise RuntimeError(
                        f"The code returned 0 rows from {len(df)} input rows. "
                        "The SQL query already applied every filter in the "
                        "question, so do not filter rows again. Return the "
                        "rows unchanged unless a calculation is requested."
                    )
                break

            except Exception as e:
                last_error = str(e) + (
                    f"\nThe failing code was:\n{code}" if code else ""
                )
                print(f"\n[PYTHON ATTEMPT {attempt} FAILED] {e}")
        else:
            raise RuntimeError(
                f"Python step failed after 3 attempts. Last error: {last_error}"
            )

        print(f"\n[PYTHON SUCCESS] Processed {len(result_df)} rows.")

        return {
            "python_code": code,
            "python_result": result_df,
            "error": None
        }

    except Exception as error:

        print(f"\n[PYTHON ERROR] {error}")

        return {"error": str(error)}

@trace_step("Analysis")
def analysis_node(state: dict) -> dict:

    attempt = state.get("analysis_attempts", 0) + 1

    try:
        df = state["python_result"]

        if df is None:
            raise ValueError(
                "No processed DataFrame available for analysis."
            )

        code = generate_analysis_code(
            question=state["question"],
            df=df,
            previous_error=state.get("error")
        )

        print(f"\n[ANALYSIS ATTEMPT {attempt}]")
        print("\n[GENERATED ANALYSIS CODE]")
        print(code)

        return {
            "analysis_code": code,
            "analysis_attempts": attempt,
            "analysis_result": None,
            "error": None
        }

    except Exception as error:

        print(f"\n[ANALYSIS NODE ERROR] {error}")

        return {
            "analysis_code": "",
            "analysis_attempts": attempt,
            "analysis_result": None,
            "error": str(error)
        }

@trace_step("Router")
def route_after_python(state: dict) -> str:
    """Route based on analysis requirement and execution status."""

    # Handle errors first
    if state.get("error"):

        attempts = state.get("analysis_attempts", 0)

        if 0 < attempts < 2:
            print(
                f"\n[ROUTER] Analysis failed. "
                f"Retrying (attempt {attempts + 1})."
            )
            return "analysis_node"

        print("\n[ROUTER] Maximum attempts reached or initial error.")
        return "final_response_node"

    # Analysis completed successfully
    if state.get("analysis_result") is not None:
        print("\n[ROUTER] Analysis completed. Moving to Final Response.")
        return "final_response_node"

    # Check initial Python processing result
    df = state.get("python_result")

    if df is None:
        return "final_response_node"

    # Pandas has already produced every requested final table.
    if state.get("final_tables"):
        return "final_response_node"

    row_threshold = 50

    if len(df) > row_threshold and (
        state.get("analysis_required", False)
        or state.get("request_mode") != "full_results"
    ):
        print(
            f"\n[ROUTER] {len(df)} rows detected. "
            "Routing to Analysis Node."
        )
        return "analysis_node"

    print(
        f"\n[ROUTER] {len(df)} rows detected. "
        "Routing directly to Final Response Node."
    )

    return "final_response_node"

# Identifier-like columns: statistics on them are meaningless
ID_COLUMN = re.compile(r"(?i)(^|_)(key|code|id|number|rank|row_num)$")

# Columns that must not be added up (percentages, averages, ratios)
NON_ADDITIVE = re.compile(r"(?i)percent|pct|share|ratio|margin|average|avg|rate|mean|median")


def fmt_value(value) -> str:
    """Format a value for the prompt: thousands separators, at most 2 decimals."""
    if pd.isna(value):
        return "none"
    if pd.api.types.is_number(value) and not isinstance(value, bool):
        number = float(value)
        return f"{int(number):,}" if number.is_integer() else f"{number:,.2f}"
    return str(value)

# -----------------------------------------------------------------------
# Build General Facts
# -----------------------------------------------------------------------

def build_general_facts(
    df: pd.DataFrame,
    max_measures: int = 3
) -> str:
    """Describe the rows in the final result passed to this function."""

    n_rows = len(df)
    lines = [
        f"Returned rows: {n_rows}",
        f"Columns: {', '.join(str(c) for c in df.columns)}",
        "Scope: statistics below describe the returned result.",
    ]

    if df.empty:
        return "\n".join(lines)

    number_cols = list(df.select_dtypes("number").columns)
    measure_cols = [c for c in number_cols if not ID_COLUMN.search(str(c))]
    text_cols = [c for c in df.columns if c not in number_cols]

    if text_cols:
        labels = df[text_cols].astype(str).agg(" / ".join, axis=1)
    else:
        labels = pd.Series(df.index.astype(str), index=df.index)

    def fmt_item(row) -> str:
        # Use the value already present in this column.
        return f"{row.label} ({fmt_value(row.value)})"

    for col in measure_cols[:max_measures]:
        tmp = pd.DataFrame({
            "label": labels,
            "value": df[col],
        }).dropna(subset=["value"])

        if tmp.empty:
            continue

        if tmp["value"].nunique() == 1:
            lines.append(
                f"{col}: all {len(tmp)} non-null values equal "
                f"{fmt_value(tmp['value'].iloc[0])}"
            )
            continue

        tmp = tmp.sort_values("value", ascending=False)
        count = len(tmp)
        rank_count = min(3, count)

        highest = ", ".join(
            fmt_item(row) for row in tmp.head(rank_count).itertuples()
        )
        lowest = ", ".join(
            fmt_item(row)
            for row in tmp.tail(rank_count).iloc[::-1].itertuples()
        )

        lines.append(f"{col}: highest {rank_count} in the result = {highest}")
        lines.append(f"{col}: lowest {rank_count} in the result = {lowest}")

        if not NON_ADDITIVE.search(str(col)):
            total = tmp["value"].sum()
            lines.append(
                f"{col}: sum across {count} returned rows with a value "
                f"= {fmt_value(total)}"
            )

        if count >= 3:
            mean_val = tmp["value"].mean()
            median_val = tmp["value"].median()
            above_mean = int((tmp["value"] > mean_val).sum())

            lines.append(
                f"{col}: average = {fmt_value(mean_val)}, "
                f"median = {fmt_value(median_val)} "
                f"({above_mean} of {count} above average)"
            )

        first = tmp.iloc[0]
        second = tmp.iloc[1]
        last = tmp.iloc[-1]

        if second["value"] > 0:
            ratio = first["value"] / second["value"]
            lines.append(
                f"{col}: {first['label']} is {ratio:.2f}x "
                f"second-place {second['label']} in the result"
            )

        if last["value"] > 0:
            ratio = first["value"] / last["value"]
            lines.append(
                f"{col}: {first['label']} is {ratio:.2f}x "
                f"lowest {last['label']} in the result"
            )

    def describe_counts(counts) -> str:
        return ", ".join(
            f"{name} = {count} ({count / n_rows * 100:.2f}% of returned rows)"
            for name, count in counts.items()
        )

    for col in text_cols:
        distinct = df[col].nunique()

        if 1 < distinct <= 15 and distinct < n_rows:
            counts = df[col].value_counts()

            if distinct <= 8:
                lines.append(
                    f"{col}: {distinct} distinct values, "
                    f"all listed: {describe_counts(counts)}"
                )
            else:
                lines.append(
                    f"{col}: {distinct} distinct values. "
                    f"Most frequent five: {describe_counts(counts.head(5))}"
                )
                lines.append(
                    f"{col}: least frequent two (smallest first): "
                    f"{describe_counts(counts.tail(2).iloc[::-1])}"
                )

    return "\n".join(lines)

def build_ranked_facts(
    df: pd.DataFrame,
    ranking: dict
) -> str | None:
    """
    Generate calculated facts for ranked results.

    Supports different entities, measures, ranking directions
    and optional percentage contributions.

    Returns None when the ranking cannot be verified so that
    the application can use general fact generation.
    """

    # Step 1: Check whether ranking metadata is available.
    # Rankings within groups require separate handling.
    if not isinstance(ranking, dict):
        return None

    if ranking.get("grouped") is not False:
        return None

    # Step 2: Read the actual column names from the SQL plan.
    key = ranking.get("key_column")
    name = ranking.get("name_column")
    metric = ranking.get("metric")
    direction = ranking.get("direction")

    # Step 3: Validate the ranking direction and DataFrame.
    if direction not in ("top", "bottom"):
        return None

    if df.empty or not df.columns.is_unique:
        return None

    # Step 4: Ensure all required columns are available.
    required = [key, name, metric, "rank"]

    if not all(
        isinstance(column, str) and column in df.columns
        for column in required
    ):
        return None

    # Step 5: Avoid calculations using missing values.
    if df[required].isna().any().any():
        return None

    # Each entity must appear only once in the ranking.
    if not df[key].is_unique:
        return None

    # Step 6: Validate the rank values.
    # Expected ranks are 1, 2, 3 and so on.
    ranks = pd.to_numeric(
        df["rank"],
        errors="coerce"
    )

    if sorted(ranks.tolist()) != list(range(1, len(df) + 1)):
        return None

    # Step 7: Arrange records according to their actual rank.
    ordered = df.iloc[ranks.argsort()].reset_index(drop=True)

    # Convert the ranking measure into numeric values.
    values = pd.to_numeric(
        ordered[metric],
        errors="coerce"
    )

    if not values.map(math.isfinite).all():
        return None

    # Step 8: Verify that the ranking follows the requested order.
    if direction == "top" and not values.is_monotonic_decreasing:
        return None

    if direction == "bottom" and not values.is_monotonic_increasing:
        return None

    # Convert technical column names into readable labels.
    # Example: total_quantity becomes total quantity.
    label = metric.replace("_", " ")

    # Step 9: Prepare basic ranking facts.
    lines = [
        f"Ranking direction: {direction}.",
        f"Ranked entries shown: {len(df)}.",
        f"Rank 1: {ordered.at[0, name]}.",
        f"Rank 1 {label}: {fmt_value(values.iloc[0])}.",
        "Currency is unspecified. Omit currency symbols.",
    ]

    # Step 10: Handle percentage contribution questions.
    if "share_of_total_pct" in df.columns:

        # A combined percentage requires an additive measure
        # and the original overall denominator.
        if "__share_denominator" not in df.columns:
            return None

        if ranking.get("additive") is not True:
            return None

        totals = pd.to_numeric(
            ordered["__share_denominator"],
            errors="coerce"
        )

        total = totals.iloc[0]

        # Every ranked entity must use the same valid denominator.
        if (
            totals.isna().any()
            or totals.nunique() != 1
            or not math.isfinite(total)
            or total <= 0
        ):
            return None

        # Step 11: Read percentages calculated by SQL or Pandas.
        shares = pd.to_numeric(
            ordered["share_of_total_pct"],
            errors="coerce"
        )

        # Independently calculate the expected percentages.
        expected = 100.0 * values / total

        # Allow a small difference caused by rounding.
        if (
            shares.isna().any()
            or not ((shares - expected).abs() <= 0.005).all()
        ):
            return None

        # Step 12: Calculate the combined value and percentage.
        subtotal = math.fsum(values)
        combined_share = 100 * subtotal / total

        lines.extend([
            f"Overall {label} in scope: {fmt_value(total)}",
            f"Rank 1 share: {expected.iloc[0]:.2f}%",
            f"Combined {label} shown: {fmt_value(subtotal)}",
            f"Combined share: {combined_share:.2f}%",
        ])

    # Step 13: Return the calculated facts as text.
    return "\n".join(lines)

def build_facts(
    df: pd.DataFrame,
    table_plan: dict | None = None,
    max_measures: int = 3
) -> str:
    """
    Common entry point for generating facts.

    Selects the appropriate fact generation function
    based on the requested table's metadata.
    """

    # Step 1: Retrieve ranking information from the planner.
    ranking = (table_plan or {}).get("ranking")

    # Step 2: Use specialized facts for ranked shortlists.
    # Complete rankings may contain a specific entity that
    # the user has asked about, so retain the general path.
    if (
        isinstance(ranking, dict)
        and ranking.get("limit") is not None
    ):
        facts = build_ranked_facts(df, ranking)

        if facts:
            print("[FACTS] Using generic ranked facts.")
            return facts

        print("[FACTS] Ranking validation failed. Using general facts.")

    # Step 3: Remove internal calculation columns before
    # calculating general statistics.
    visible_df = df.drop(
        columns=["__share_denominator"],
        errors="ignore"
    )

    # Step 4: Calculate general statistics over all returned rows.
    lines = [
        build_general_facts(visible_df, max_measures)
    ]

    # Step 5: Preserve the original overall denominator
    # whenever it is available and consistent.
    if (
        "__share_denominator" in df.columns
        and "share_of_total_pct" in df.columns
    ):
        totals = pd.to_numeric(
            df["__share_denominator"],
            errors="coerce"
        )

        if (
            totals.notna().all()
            and totals.nunique() == 1
            and math.isfinite(totals.iloc[0])
            and totals.iloc[0] > 0
        ):
            lines.append(
                f"Overall total in scope: {fmt_value(totals.iloc[0])}"
            )

    # Step 6: Include individual records only for small results.
    if len(visible_df) <= 25:
        lines.extend([
            "Values:",
            visible_df.to_string(index=False),
        ])

    print("[FACTS] Using general facts.")

    return "\n".join(lines)

@trace_step("Final response")
def final_response_node(state: dict) -> dict:
    """Write a plain-language answer using the completed result tables."""

    error = state.get("error")

    # An unsupported question already has a reason from the planner.
    if error and str(error).startswith("UNSUPPORTED:"):
        reason = str(error).split(":", 1)[1].strip()
        return {
            "final_response": f"I can't answer that from the available data. {reason}",
            "error": None,
        }

    # Keep the original error in state so Flask can show its details.
    if error:
        return {
            "final_response": (
                "I couldn't complete that request. "
                "The technical details are shown below."
            )
        }

    try:
        question = state["question"]

        # Multi-table requests already have titled DataFrames in final_tables.
        # Use those same tables so the written answer matches what Flask shows.
        tables = state.get("final_tables") or []

        # Single-result requests use the existing analysis or Python output.
        if not tables:
            df = state.get("analysis_result")
            if df is None:
                df = state.get("python_result")

            if df is None:
                return {"final_response": "No processed data is available."}

            requested = state.get("requested_tables") or []
            title = requested[0].get("title") if len(requested) == 1 else None
            tables = [{"title": title or "Result", "df": df}]

        # Build facts separately for each table. A shortlist and its full
        # breakdown overlap, so their totals must never be added together.
        # Store the calculated facts for each result table.
        sections = []
        has_data = False

        # Retrieve the original table descriptions from the planner.
        requested_tables = state.get("requested_tables") or []

        # Process every completed result table separately.
        for index, table in enumerate(tables):

            title = table["title"]
            df = table["df"]

            # Handle tables containing no meaningful records.
            if df.empty or df.isna().to_numpy().all():
                sections.append(
                    f"Result: {title}\nNo matching records."
                )
                continue

            has_data = True

            # Match each completed table with its original plan.
            # The multi-table Python node preserves the same order.
            table_plan = (
                requested_tables[index]
                if index < len(requested_tables)
                else {}
            )

            # Generate facts using the common function.
            facts = build_facts(
                df=df,
                table_plan=table_plan
            )

            # Prepare the information for the final answer model.
            sections.append(
                f"Result: {title}\n{facts}"
            )

        if not has_data:
            return {
                "final_response": "No records were found for this request.",
                "error": None,
            }

        system_prompt = """
You write answers for the GoSales data assistant. The user can see the
result tables directly below your answer. Write in plain business language.

ANSWER THE QUESTION
- Lead with what the user asked for. A simple question usually needs one
  or two sentences. For a question with several parts, address each part.
- For a count, state what was counted. Treat a record count as an entity
  count only when each record represents one distinct entity.
- For a ranking, name the first-ranked item and its value. Use wording
  that matches the measure and direction: "most common retailer type",
  "highest revenue", or "lowest sales quantity".
- When the visible table lists the ranked items, summarize the main finding
  in prose. Repeat the full list only if the user asks for it in the answer.

HANDLE SHARES AND PERCENTAGES
- For a share-of-total question, start with the overall total and its
  scope when the current results supply a verified denominator. Then answer
  the question. For a ranked share, name the leader and its percentage.
- If the verified total is unavailable, lead directly with the supplied
  share. Never reconstruct a total from rounded percentages.
- Use the share calculated by SQL or Pandas for the requested measure.
  Values named share_of_total_pct are already on the 0–100 scale:
  1.55 means 1.55%. Do not multiply them by 100 again.
- Preserve the comparison group, including filters such as country or
  period. A share of revenue and a share of the retailer count answer
  different questions. If the scope is unclear, avoid claiming a wider one.
- A shortlist subtotal covers only the selected items. Mention their
  combined share only when the application supplies it as a calculated fact.

GROUND EVERY CLAIM
- Use only facts and values supplied for the current question. Mention
  the number of entities behind a total only when the results establish
  that count for the same group.
- A full breakdown and its shortlist can contain the same entities.
  Never add counts or totals across overlapping tables.
- Keep rankings within their scope. Fifth in a top-five list means
  fifth highest. It does not establish the lowest performer overall.
- Include comparisons, averages, or extremes when they help answer the
  question. Avoid guessing causes. If a user-supplied assumption was
  used in the calculation, mention it briefly.
- Describe the group covered by the query in plain language. For example,
  say "Canadian retailers in GoSales" for retailers filtered by home country.
  Use "market" or "market share" only when the data covers the whole market.
- For a simple ranked-share question with a visible table, use two sentences.
  First state the overall total and who it covers. Then give the shortlist's
  combined share and the leader's name and share, when supplied.
  End there. Mention each percentage once.

FORMAT FOR THE READER
- Use business terms. Say "revenue" for revenue and "units" or "sales
  quantity" for quantity. Use a currency symbol only when the supplied
  data identifies the currency.
- Use thousands separators and normally round to at most two decimal
  places. If a small positive percentage would round to 0.00%, say
  "less than 0.01%".
- Use bold sparingly for key values or names. Use bullets only when they
  improve readability. Omit fixed headings, Markdown tables, code fences,
  and instructions about pagination or downloads.
""".strip()

        data_context = "\n\n".join(sections)
        human_prompt = (
            f"User question:\n{question}\n\n"
            f"Completed results:\n{data_context}"
        )

        # # Print the exact messages used by the answer call during local testing.
        # print("\n[ANSWER SYSTEM PROMPT]")
        # print(system_prompt)
        # print("\n[ANSWER HUMAN PROMPT]")
        # print(human_prompt)
        # print("[END ANSWER INPUT]\n")
        # Use the existing tracked answer call for both single- and
        # multi-table questions.
        response = invoke_tracked("answer", llm, [
            SystemMessage(content=system_prompt),
            HumanMessage(content=human_prompt),
        ])

        # Remove Markdown table lines if the model repeats a result table.
        text = re.sub(
            r"(?m)^[ \t]*\|.*\|[ \t]*\r?\n?",
            "",
            response.content,
        ).strip()

        return {
            "final_response": text or "The results are shown below.",
            "error": None,
        }

    except Exception as exc:
        return {
            "final_response": (
                "I couldn't complete that request. "
                "The technical details are shown below."
            ),
            "error": str(exc),
        }
