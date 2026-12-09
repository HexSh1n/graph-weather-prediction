import torch
import json
from prepare_data import return_dataset
from train_gat_gru import GAT_Weather

device = "cuda" if torch.cuda.is_available() else "cpu"
train_dl, val_dl, test_dl = return_dataset()

with open('weather/graph.json', encoding='utf-8') as file:
    graph = json.load(file)

edge_index = torch.tensor(graph['edge_index'], dtype=torch.long)
edge_attr = torch.tensor(graph['edge_attr'], dtype = torch.float32)

model = GAT_Weather(edge_index, edge_attr, 14, 32).to(device)
temp_loss_fn = torch.nn.MSELoss()
precip_loss_fn = torch.nn.CrossEntropyLoss()
model.load_state_dict(torch.load("best_model.pth", map_location=device))
model.eval()

test_loss = 0.0
all_temp_err = []
all_pred_p = []
all_true_p = []

with torch.no_grad():
    for x_b, yt_b, yp_b in test_dl:
        x_b, yt_b, yp_b = x_b.to(device), yt_b.to(device), yp_b.to(device)
        pt, pp = model(x_b)
        loss = temp_loss_fn(pt, yt_b) + precip_loss_fn(pp.reshape(-1, 4), yp_b.reshape(-1))
        test_loss += loss.item()
        all_temp_err.append((pt - yt_b).abs().cpu())
        all_pred_p.append(pp.argmax(dim=-1).reshape(-1).cpu())
        all_true_p.append(yp_b.reshape(-1).cpu())

temp_err = torch.cat(all_temp_err, dim=0)
mae_all = temp_err.mean().item()
mae_max = temp_err[..., 0].mean().item()
mae_min = temp_err[..., 1].mean().item()

pred_p = torch.cat(all_pred_p, dim=0)
true_p = torch.cat(all_true_p, dim=0)
acc = (pred_p == true_p).float().mean().item() * 100

num_classes = 4
cm = torch.zeros((num_classes, num_classes), dtype=torch.long)
for t, p in zip(true_p, pred_p):
    cm[t, p] += 1

print(f"Test -> loss: {test_loss / len(test_dl):.3f} | temp MAE: {mae_all:.3f}°C (max: {mae_max:.3f}°C, min: {mae_min:.3f}°C) | precip Acc: {acc:.1f}%\n")

labels = ["0: dry (<0.1)", "1: light (0.1-2.5)", "2: mod (2.5-10)", "3: heavy (>=10)"]
print("Confusion Matrix (rows = true, cols = pred):")
print(f"{'':20s}" + "".join(f"{f'pred {c}':>10s}" for c in range(num_classes)))
for c in range(num_classes):
    row_str = "".join(f"{cm[c, j].item():10d}" for j in range(num_classes))
    print(f"{labels[c]:20s}{row_str}")

print("\nPer-class metrics:")
f1_scores = []
for c in range(num_classes):
    tp = cm[c, c].item()
    fp = cm[:, c].sum().item() - tp
    fn = cm[c, :].sum().item() - tp
    support = cm[c, :].sum().item()
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    f1_scores.append(f1)
    print(f"  {labels[c]:20s} | precision: {prec:.3f} | recall: {rec:.3f} | F1: {f1:.3f} | support: {support}")

print(f"\nMacro F1: {sum(f1_scores) / num_classes:.3f}")