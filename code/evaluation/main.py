import os
import sys
import pandas as pd

# Add code/ directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from router import MessageNotificationRouter

def evaluate():
    data_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'dataset')
    sample_path = os.path.join(data_dir, 'sample_messages.csv')

    if not os.path.exists(sample_path):
        print(f"Error: Sample messages file not found at {sample_path}")
        return

    sample_df = pd.read_csv(sample_path)
    router = MessageNotificationRouter(data_dir=data_dir)

    total = len(sample_df)
    action_correct = 0
    type_correct = 0
    exact_correct = 0
    evidence_correct = 0
    brier_err = 0.0
    brier_at_err = 0.0

    print(f"Evaluating {total} sample messages...\n")

    for idx, row in sample_df.iterrows():
        msg_dict = row.to_dict()
        pred = router.route_message(msg_dict)

        true_action = row['action']
        true_type = row['message_type']
        true_evidence = str(row['evidence_message_ids'])

        pred_action = pred['action']
        pred_type = pred['message_type']
        pred_evidence = str(pred['evidence_message_ids'])

        is_action_ok = (true_action == pred_action)
        is_type_ok = (true_type == pred_type)
        is_exact_ok = is_action_ok and is_type_ok
        is_evidence_ok = (true_evidence == pred_evidence)
        is_full_ok = is_exact_ok and is_evidence_ok

        if is_action_ok:
            action_correct += 1
        if is_type_ok:
            type_correct += 1
        if is_exact_ok:
            exact_correct += 1
        if is_evidence_ok:
            evidence_correct += 1

        conf = float(pred['confidence'])
        # Full Brier: correct means action+type+evidence all match, so evidence
        # quality is actually reflected in the score.
        brier_err += (1.0 - conf) ** 2 if is_full_ok else (0.0 - conf) ** 2
        # Diagnostic Brier ignoring evidence, for comparison.
        brier_at_err += (1.0 - conf) ** 2 if is_exact_ok else (0.0 - conf) ** 2

        print(f"[{row['message_id']}] Action: {'PASS' if is_action_ok else 'FAIL'} ({pred_action} vs {true_action}) | Type: {'PASS' if is_type_ok else 'FAIL'} ({pred_type} vs {true_type}) | Ev: {'PASS' if is_evidence_ok else 'FAIL'} ({pred_evidence} vs {true_evidence})")

    brier = brier_err / total
    brier_at = brier_at_err / total

    print("\n" + "="*50)
    print(f"Action Accuracy: {action_correct}/{total} ({action_correct/total*100:.2f}%)")
    print(f"Message Type Accuracy: {type_correct}/{total} ({type_correct/total*100:.2f}%)")
    print(f"Exact Action + Type: {exact_correct}/{total} ({exact_correct/total*100:.2f}%)")
    print(f"Evidence Match Accuracy: {evidence_correct}/{total} ({evidence_correct/total*100:.2f}%)")
    print(f"Brier Score (action+type+evidence): {brier:.6f}")
    print(f"Brier Score (action+type only): {brier_at:.6f}")
    print("="*50)

if __name__ == '__main__':
    evaluate()
