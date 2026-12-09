import torch
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from prepare_data import return_dataset
import json
import time

with open('weather/graph.json', encoding='utf-8') as file:
    graph = json.load(file)

edge_index = torch.tensor(graph['edge_index'], dtype=torch.long)
edge_attr = torch.tensor(graph['edge_attr'], dtype = torch.float32)

class GAT_Weather(torch.nn.Module):
    def __init__(self, edge_index, edge_attr, inp: int, hidden: int, edge_data: int = 3):
        super().__init__()
        self.register_buffer("edge_index", edge_index)
        self.register_buffer("edge_attr", edge_attr)
        self.conv1 = GATv2Conv(hidden, hidden, edge_dim=edge_data, dropout=0.1, heads=4, concat=False)
        self.gelu1 = torch.nn.GELU()
        self.gru = torch.nn.GRU(hidden, hidden*2, batch_first=True)
        self.linear_temp = torch.nn.Linear(hidden*2, 2)
        self.linear_precip = torch.nn.Linear(hidden*2, 4)
        self.norm = torch.nn.LayerNorm(hidden)
        self.lin_input = torch.nn.Linear(inp, hidden)
        self.norm_encoder = torch.nn.LayerNorm(hidden)
        self.silu = torch.nn.SiLU()
        self.dropout = torch.nn.Dropout(0.2)

    def forward(self, x):
        batch, days, cities, features = x.shape
        week = []
        batched_edge_index= []
        batched_attr = []
        local = self.lin_input(x)
        local = self.norm_encoder(local)
        local =self.silu(local)
        for b in range(batch):
            a = self.edge_index + b * cities
            batched_attr.append(self.edge_attr)
            batched_edge_index.append(a)
        batched_edge_index = torch.cat(batched_edge_index, 1)
        batched_attr = torch.cat(batched_attr, dim=0)
        for t in range(days):
            local_day = local[:, t, :, :].reshape(batch*cities, -1)
            temp = self.conv1(local_day , batched_edge_index , batched_attr)
            temp = self.norm(local_day+temp)
            temp = self.gelu1(temp)
            week.append(temp)
        x = torch.stack(week, 1)
        output, _ = self.gru(x)
        x = output[:, -1, :].reshape(batch, cities, -1)
        x = self.dropout(x)
        x_temp = self.linear_temp(x)
        x_precip = self.linear_precip(x)
        return x_temp, x_precip

def train():
    model = GAT_Weather(edge_index, edge_attr, 14, 32)
    temp_loss = torch.nn.MSELoss()
    precip_loss = torch.nn.CrossEntropyLoss()
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5)
    
    train_dl, val_dl, test_dl = return_dataset()
    val_y_temp = torch.cat([yb_t for _, yb_t, _ in val_dl], dim=0)
    val_y_precip = torch.cat([yb_p for _, _, yb_p in val_dl], dim=0)
    baseline_mae = val_y_temp.abs().mean().item()
    majority_class = torch.bincount(val_y_precip.reshape(-1)).argmax().item()
    baseline_acc = (val_y_precip == majority_class).float().mean().item() * 100
    print(f"Baseline val -> temp MAE: {baseline_mae:.3f} °C | precip acc (class {majority_class}): {baseline_acc:.1f}%\n")
    
    epochs = 50
    best_val_loss = float("inf")
    
    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
    
        model.train()
        train_loss = 0.0
        train_temp_mae = 0.0
        train_precip_correct = 0
        train_precip_total = 0
    
        for x_batch, y_temp_batch, y_precip_batch in train_dl:
            optimizer.zero_grad()
            pred_temp, pred_precip = model(x_batch)
            loss_t = temp_loss(pred_temp, y_temp_batch)
            loss_p = precip_loss(pred_precip.reshape(-1, 4), y_precip_batch.reshape(-1))
            loss = loss_t + loss_p
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_temp_mae += (pred_temp.detach() - y_temp_batch).abs().mean().item()
            train_precip_correct += (pred_precip.argmax(dim=-1) == y_precip_batch).sum().item()
            train_precip_total += y_precip_batch.numel()

        model.eval()
        val_loss = 0.0
        val_temp_mae = 0.0
        val_precip_correct = 0
        val_precip_total = 0

        with torch.no_grad():
            for x_batch, y_temp_batch, y_precip_batch in val_dl:
                val_temp, val_precip = model(x_batch)
                loss_t = temp_loss(val_temp, y_temp_batch)
                loss_p = precip_loss(val_precip.reshape(-1, 4), y_precip_batch.reshape(-1))
                val_loss += (loss_t + loss_p).item()
                val_temp_mae += (val_temp - y_temp_batch).abs().mean().item()
                val_precip_correct += (val_precip.argmax(dim=-1) == y_precip_batch).sum().item()
                val_precip_total += y_precip_batch.numel()

        avg_train_loss = train_loss / len(train_dl)
        avg_train_mae = train_temp_mae / len(train_dl)
        avg_train_acc = train_precip_correct / train_precip_total * 100

        avg_val_loss = val_loss / len(val_dl)
        avg_val_mae = val_temp_mae / len(val_dl)
        avg_val_acc = val_precip_correct / val_precip_total * 100

        dt = time.perf_counter() - t0
        best_mark = ""
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_model.pth")
            best_mark = " *best"

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{epochs} ({dt:.1f}s) | LR: {current_lr:.2e} | "
            f"Train loss: {avg_train_loss:.3f}, MAE: {avg_train_mae:.3f}°C, Acc:"
            f" {avg_train_acc:.1f}% | Val loss: {avg_val_loss:.3f}, MAE:"
            f" {avg_val_mae:.3f}°C, Acc: {avg_val_acc:.1f}%{best_mark}")

        scheduler.step(avg_val_loss)

if __name__ == "__main__": train()