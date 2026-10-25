import csv

with open('runs/segment/runs/segment/yolo11n-seg-18c-final_master150/results.csv', 'r') as f:
    reader = csv.reader(f)
    header = [h.strip() for h in next(reader)]
    rows = list(reader)

print(f"Total epochs recorded: {len(rows)}")

# 마지막 에포크
last_row = rows[-1]
last_dict = {h: v.strip() for h, v in zip(header, last_row)}

# 최고 지표 탐색
b50_idx = header.index('metrics/mAP50(B)')
b95_idx = header.index('metrics/mAP50-95(B)')
m50_idx = header.index('metrics/mAP50(M)')
m95_idx = header.index('metrics/mAP50-95(M)')
ep_idx = header.index('epoch')

best_b50_row = max(rows, key=lambda r: float(r[b50_idx]))
best_m50_row = max(rows, key=lambda r: float(r[m50_idx]))
best_b95_row = max(rows, key=lambda r: float(r[b95_idx]))
best_m95_row = max(rows, key=lambda r: float(r[m95_idx]))

print("\n=== 최고 성적 (Best Metrics) ===")
print(f"Bbox mAP50       : {float(best_b50_row[b50_idx])*100:.2f}% (Epoch {best_b50_row[ep_idx].strip()})")
print(f"Bbox mAP50-95    : {float(best_b95_row[b95_idx])*100:.2f}% (Epoch {best_b95_row[ep_idx].strip()})")
print(f"Mask mAP50 (핵심): {float(best_m50_row[m50_idx])*100:.2f}% (Epoch {best_m50_row[ep_idx].strip()})")
print(f"Mask mAP50-95    : {float(best_m95_row[m95_idx])*100:.2f}% (Epoch {best_m95_row[ep_idx].strip()})")

print("\n=== 최종 에포크 (Epoch 150) 성적 ===")
print(f"Bbox mAP50       : {float(last_dict['metrics/mAP50(B)'])*100:.2f}%")
print(f"Mask mAP50       : {float(last_dict['metrics/mAP50(M)'])*100:.2f}%")
print(f"Mask mAP50-95    : {float(last_dict['metrics/mAP50-95(M)'])*100:.2f}%")
