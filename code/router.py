import os
import re
import pandas as pd
from agents import OrchestratorAgent

class MessageNotificationRouter:
    def __init__(self, data_dir="dataset"):
        self.data_dir = data_dir
        self.load_datasets()
        self.orchestrator = OrchestratorAgent(self.context_db)

    def load_datasets(self):
        def load_csv(name):
            path = os.path.join(self.data_dir, name)
            return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

        users = load_csv("users.csv")
        groups = load_csv("groups.csv")
        group_members = load_csv("group_members.csv")
        business_accounts = load_csv("business_accounts.csv")
        user_business_history = load_csv("user_business_history.csv")
        message_history = load_csv("message_history.csv")
        message_events = load_csv("message_events.csv")
        images = load_csv("images.csv")
        voice_notes = load_csv("voice_notes.csv")

        users_map = users.set_index("user_id").to_dict("index") if not users.empty else {}
        groups_map = groups.set_index("group_id").to_dict("index") if not groups.empty else {}
        
        group_members_map = {}
        if not group_members.empty:
            for _, row in group_members.iterrows():
                group_members_map[(row["group_id"], row["user_id"])] = row.to_dict()

        business_map = business_accounts.set_index("business_id").to_dict("index") if not business_accounts.empty else {}

        user_biz_map = {}
        if not user_business_history.empty:
            for _, row in user_business_history.iterrows():
                user_biz_map[(row["user_id"], row["business_id"])] = row.to_dict()

        self.context_db = {
            "users": users,
            "groups": groups,
            "group_members": group_members,
            "business_accounts": business_accounts,
            "user_business_history": user_business_history,
            "message_history": message_history,
            "message_events": message_events,
            "images": images,
            "voice_notes": voice_notes,
            "users_map": users_map,
            "groups_map": groups_map,
            "group_members_map": group_members_map,
            "business_map": business_map,
            "user_biz_map": user_biz_map
        }

    def route_message(self, msg):
        return self.orchestrator.route(msg)
