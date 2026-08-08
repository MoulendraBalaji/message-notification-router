import os
import sys
import pandas as pd
from router import MessageNotificationRouter

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(base_dir, '..', 'dataset')
    messages_path = os.path.join(data_dir, 'messages.csv')
    output_path = os.path.join(data_dir, 'output.csv')

    print(f"Loading incoming messages from {messages_path}...")
    messages_df = pd.read_csv(messages_path)

    router = MessageNotificationRouter(data_dir=data_dir)

    results = []
    print(f"Processing {len(messages_df)} incoming messages...")

    for idx, row in messages_df.iterrows():
        msg_dict = row.to_dict()
        pred = router.route_message(msg_dict)

        results.append({
            "message_id": pred["message_id"],
            "action": pred["action"],
            "message_type": pred["message_type"],
            "reason": pred["reason"],
            "confidence": round(float(pred["confidence"]), 2),
            "evidence_message_ids": pred["evidence_message_ids"]
        })

    out_df = pd.DataFrame(results)

    # Reorder columns explicitly per Project Contract
    out_cols = ["message_id", "action", "message_type", "reason", "confidence", "evidence_message_ids"]
    out_df = out_df[out_cols]

    out_df.to_csv(output_path, index=False)
    print(f"Successfully generated predictions for {len(out_df)} messages -> {output_path}")

if __name__ == '__main__':
    main()
