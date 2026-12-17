# Import dataclass and field for creating structured objects.
from dataclasses import dataclass, field

# Import Lock to manage concurrent requests.
from threading import Lock

# Import Pandas for DataFrame type definitions.
import pandas as pd

# Import the QuestionRecord dataclass from models.py.
from .models import QuestionRecord

from time import monotonic
from uuid import uuid4
from copy import deepcopy

# ============================================================
# Custom exception for closed or expired conversations
# ============================================================

class ChatClosed(Exception):

    """Raised when a conversation is no longer active."""

# ============================================================
# Internal structure for an individual conversation
# ============================================================

@dataclass
class _Chat:

    # Time when the conversation was last accessed.
    touched: float

    # Conversation messages displayed in the browser.
    messages: list[dict] = field(default_factory=list)

    # Store all retained question records using Question IDs.
    questions: dict[str, QuestionRecord] = field(
        default_factory=dict
    )

    # Store actual Pandas DataFrames using Dataset IDs.
    frames: dict[str, pd.DataFrame] = field(
        default_factory=dict
    )

    # Separate execution lock for this conversation.
    execution: Lock = field(default_factory=Lock)

# ============================================================
# Conversation Store
# ============================================================

class ConversationStore:

    def __init__(self):

        # Dictionary containing all active conversations.
        self._chats: dict[str, _Chat] = {}

        # Protect shared conversation storage.
        self._lock = Lock()

    # --------------------------------------------------------
    # Create or retrieve a conversation
    # --------------------------------------------------------

    def open(self, chat_id=None):

        """
        Retrieve an existing conversation or create
        a new conversation when required.
        """

        # Protect shared conversation storage.
        with self._lock:

            # Check whether the Chat ID already exists.
            if chat_id not in self._chats:

                # Generate a new unique Chat ID.
                chat_id = uuid4().hex

                # Create a new conversation object.
                self._chats[chat_id] = _Chat(
                    touched=monotonic()
                )

            # Update the last activity time.
            self._chats[chat_id].touched = monotonic()

            # Return the active Chat ID.
            return chat_id

    # --------------------------------------------------------
    # Retrieve an existing active conversation
    # --------------------------------------------------------

    def _active(self, chat_id):

        """
        Retrieve an existing conversation and verify
        that it has not been closed.
        """

        # Retrieve the conversation object.
        chat = self._chats.get(chat_id)

        # Stop processing if the conversation no longer exists.
        if chat is None:

            raise ChatClosed(
                "Conversation is no longer active."
            )

        # Update the last activity time.
        chat.touched = monotonic()

        # Return the complete conversation object.
        return chat

    # --------------------------------------------------------
    # Save conversation messages and analytical results
    # --------------------------------------------------------

    def save(self, chat_id, messages, record=None, frames=None):

        """
        Save conversation messages, question records
        and their associated DataFrames.
        """

        # Create an independent copy of the messages.
        messages = deepcopy(messages)

        # Protect shared conversation storage.
        with self._lock:

            # Retrieve the active conversation.
            chat = self._active(chat_id)

            # Store analytical results when available.
            if record is not None:

                # Store the QuestionRecord using Question ID.
                chat.questions[record.question_id] = record

                # Store the associated DataFrames.
                if frames is not None:
                    chat.frames.update(frames)

            # Append the new conversation messages.
            chat.messages.extend(messages)

    # --------------------------------------------------------
    # Retrieve conversation messages
    # --------------------------------------------------------

    def history(self, chat_id):

        """
        Return an independent copy of the conversation
        messages belonging to the specified Chat ID.
        """

        with self._lock:

            # Retrieve the active conversation.
            chat = self._active(chat_id)

            # Take a snapshot of the current message list.
            messages = list(chat.messages)

        # Return an independent copy of the messages.
        return deepcopy(messages)

    # --------------------------------------------------------
    # Retrieve stored analytical question records
    # --------------------------------------------------------

    def questions(self, chat_id):

        """
        Return all retained QuestionRecord objects
        belonging to the specified conversation.
        """

        with self._lock:

            # Retrieve the active conversation.
            chat = self._active(chat_id)

            # Return the stored question records.
            return tuple(chat.questions.values())

    # --------------------------------------------------------
    # Retrieve a stored Pandas DataFrame
    # --------------------------------------------------------

    def read_frame(
        self,
        chat_id,
        dataset_id,
        *,
        rows=slice(None),
        columns=slice(None)
    ):

        """
        Return an independent copy of a stored DataFrame.

        Optionally retrieve selected rows and columns.
        """

        with self._lock:

            # Retrieve the active conversation.
            chat = self._active(chat_id)

            # Retrieve the original stored DataFrame.
            frame = chat.frames[dataset_id]

        # Return an independent working copy.
        return frame.iloc[rows, columns].copy(deep=True)

    # --------------------------------------------------------
    # Retrieve an individual displayed result table
    # --------------------------------------------------------

    def table(self, chat_id, table_id):

        """
        Retrieve a displayed result table belonging
        to the current conversation.
        """

        with self._lock:

            # Retrieve the active conversation.
            chat = self._active(chat_id)

            # Search through the conversation messages.
            for message in chat.messages:

                # Retrieve all tables belonging to this message.
                for table in message.get("tables", []):

                    # Check whether the Table ID matches.
                    if table["id"] == table_id:

                        # Return an independent copy.
                        return deepcopy(table)

        # Table does not exist in the current conversation.
        raise KeyError(table_id)

    # --------------------------------------------------------
    # Delete an existing conversation
    # --------------------------------------------------------

    def close(self, chat_id):

        """
        Remove a conversation and release its stored
        messages, question records and DataFrames.
        """

        # Protect shared conversation storage.
        with self._lock:

            # Remove the conversation if it exists.
            self._chats.pop(chat_id, None)