import json
import os

class JsonConvoStorage:
    def __init__(self, session_id: str, storage_file='chatbot_sessions.json'):
        self.storage_file = storage_file
        self.session_id = session_id

        if not os.path.exists(self.storage_file):
            with open(self.storage_file, 'w') as file:
                json.dump({}, file)  # Initialize the JSON file with an empty dictionary

        data = self._load_data()
        if session_id not in data:
            data[session_id] = []
            self._save_data(data)

    def _load_data(self):
        with open(self.storage_file, 'r') as file:
            return json.load(file)

    def _save_data(self, data):
        with open(self.storage_file, 'w') as file:
            json.dump(data, file, indent=4)

    def add_message(self, message):
        data = self._load_data()
        data[self.session_id].append(message)
        self._save_data(data)

    def get_conversation(self):
        data = self._load_data()
        return data[self.session_id]

    def delete_session(self):
        data = self._load_data()
        if self.session_id in data:
            del data[self.session_id]
            self._save_data(data)

    def list_sessions(self):
        data = self._load_data()
        return list(data.keys())