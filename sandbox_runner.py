"""Runs LLM-written pandas code in a child process."""

import ast
import builtins
import io
import json
import sys

import numpy as np
import pandas as pd

BANNED_NAMES = {
    "open", "exec", "eval", "compile", "getattr", "setattr", "delattr",
    "globals", "locals", "vars", "input", "breakpoint", "__import__",
    "os", "sys", "subprocess", "importlib", "builtins", "shutil", "socket",
}

BANNED_ATTRS = {
    "read_csv", "read_excel", "read_json", "read_pickle", "read_sql",
    "read_parquet", "read_html", "read_table", "read_clipboard",
    "to_csv", "to_excel", "to_json", "to_pickle", "to_sql", "to_parquet",
    "to_clipboard", "to_hdf", "to_html", "to_feather",
    "load", "save", "savetxt", "loadtxt", "genfromtxt", "fromfile",
    "tofile", "memmap", "eval", "query", "io", "os", "sys", "system", "popen",
}

BANNED_ATTRS |= {
    "fromregex", "DataSource", "ExcelFile", "ExcelWriter", "HDFStore",
}

ALLOWED_TO_METHODS = {
    "to_datetime", "to_numeric", "to_timedelta", "to_dict", "to_list",
    "to_numpy", "to_frame", "to_period", "to_timestamp", "to_series",
}

SAFE_BUILTINS = {
    name: getattr(builtins, name)
    for name in (
        "abs", "all", "any", "bool", "dict", "enumerate", "filter",
        "float", "int", "isinstance", "len", "list", "map", "max", "min",
        "range", "reversed", "round", "set", "sorted", "str", "sum",
        "tuple", "zip", "Exception", "ValueError", "KeyError", "TypeError",
    )
}


def validate_code(code: str):
    """Return an error message, or None if the code passes."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"Syntax error: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return "Imports are not allowed. df, pd and np are already available."
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            return "global/nonlocal are not allowed."
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("_") or node.attr in BANNED_ATTRS:
                return f"Attribute '{node.attr}' is not allowed."
            if node.attr.startswith("read_"):
                return f"Attribute '{node.attr}' is not allowed."
            if node.attr.startswith("to_") and node.attr not in ALLOWED_TO_METHODS:
                return f"Attribute '{node.attr}' is not allowed."
        if isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in BANNED_NAMES:
                return f"Name '{node.id}' is not allowed."
    return None


def emit(obj):
    """Send one JSON response back to the parent Flask process."""
    sys.stdout.write(json.dumps(obj))


def serialize_frame(frame: pd.DataFrame, *, require_unique_columns=False) -> str:
    """Prepare one result table for display and convert it to JSON."""

    # A Pandas groupby can store labels such as retailer or month in the
    # index. Move those labels into columns so they appear in the UI.
    idx = frame.index

    if (
        isinstance(idx, pd.MultiIndex)
        or idx.name is not None
        or not pd.api.types.is_integer_dtype(idx)
    ):
        frame = frame.reset_index()
    else:
        # An ordinary integer index is just a row position.
        # A user-facing rank should be an explicit column named "rank".
        frame = frame.reset_index(drop=True)

    # Aggregations can produce two-level headings such as ("revenue", "sum").
    # Convert them into readable column names such as "revenue_sum".
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = [
            "_".join(str(part) for part in column if str(part))
            for column in frame.columns
        ]
    else:
        frame.columns = [str(column) for column in frame.columns]

    # For the new multi-table path, catch duplicate display names after
    # formatting so the generator can correct them on its next attempt.
    if require_unique_columns and not frame.columns.is_unique:
        raise ValueError("Each result table must have distinct column names.")

    return frame.to_json(orient="split", date_format="iso")


def main():
    """Read the input, run the validated code, and return its result."""
    try:
        payload = json.load(sys.stdin)
        code = payload["code"]

        # Existing callers omit this field and receive one DataFrame.
        # A multi-table caller supplies the number of tables in the plan.
        expected_tables = payload.get("expected_tables", 0)

        if type(expected_tables) is not int or expected_tables < 0:
            raise ValueError("expected_tables must be a non-negative integer.")

        error = validate_code(code)
        if error:
            emit({"ok": False, "error": error})
            return

        # Restore the DataFrame supplied by the parent process.
        df = pd.read_json(
            io.StringIO(payload["df"]),
            orient="split",
            convert_dates=False,
            dtype=False,
        )

        namespace = {
            "__builtins__": SAFE_BUILTINS,
            "df": df,
            "pd": pd,
            "np": np,
        }

        exec(compile(code, "<llm_code>", "exec"), namespace)
        result = namespace.get("result")

        # Multi-table mode: expect one DataFrame per planned table.
        # Preserve their order so the parent can match each one to its title.
        if expected_tables > 0:
            if not isinstance(result, list):
                raise TypeError(
                    "Assign a list of DataFrames to result, in requested table order."
                )

            if len(result) != expected_tables:
                raise ValueError(
                    f"Expected {expected_tables} result tables, received {len(result)}."
                )

            tables = []

            for position, frame in enumerate(result, start=1):
                if not isinstance(frame, pd.DataFrame):
                    raise TypeError(
                        f"Result table {position} must be a Pandas DataFrame."
                    )

                tables.append(
                    serialize_frame(frame, require_unique_columns=True)
                )

            emit({"ok": True, "tables": tables})
            return

        # Single-result mode: preserve the behavior used by python_node,
        # analysis execution, and any existing LangChain tool callers.
        if result is None:
            raise ValueError(
                "Assign the final DataFrame to a variable named `result`."
            )

        if isinstance(result, pd.Series):
            result = result.reset_index()
        elif not isinstance(result, pd.DataFrame):
            result = pd.DataFrame({"VALUE": [result]})

        emit({"ok": True, "df": serialize_frame(result)})

    except Exception as exc:
        emit({"ok": False, "error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()