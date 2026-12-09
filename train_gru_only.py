import torch
import torch.nn.functional as F
from prepare_data import return_dataset
import json
import time

class GRU_Weather(torch.nn.Module):
    def __init__(self, inp: int, hidden: int):
        super().__init__()
        self.input_lin = torch.nn.Linear(inp, hidden)
        self.layer = torch.nn.LayerNorm(hidden)
        self.gru = torch.nn.GRU(hidden, hidden*2, batch_first=True)
        self.silu = torch.nn.SiLU()
        self.gelu = torch.nn.GELU()
        self.linear = torch.nn.Linear(hidden*2, hidden)
        self.lin_temp = torch.nn.Linear(hidden,2)
        self.lin_precip = torch.nn.Linear(hidden, 4)
        self.dropout2 = torch.nn.Dropout(0.3)
    
    def forward(self, x):
        batch, days, cities, features = x.shape
        pred = self.input_lin(x)
        pred = self.layer(pred)
        pred = self.silu(pred)
        pred = pred.permute(0, 2, 1, 3)
        pred = pred.reshape(batch*cities, days, -1)
        pred = self.gru(pred)
        output, h_n = pred
        pred = output[:, -1, :].reshape(batch, cities, -1)
        pred = self.linear(pred)
        pred = self.gelu(pred)
        pred = self.dropout2(pred)
        temp = self.lin_temp(pred)
        precip = self.lin_precip(pred)
        return temp, precip

def train():
    model = GRU_Weather(14, 32)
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
            best_mark = " *best"

        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{epochs} ({dt:.1f}s) | LR: {current_lr:.2e} | "
            f"Train loss: {avg_train_loss:.3f}, MAE: {avg_train_mae:.3f}°C, Acc:"
            f" {avg_train_acc:.1f}% | Val loss: {avg_val_loss:.3f}, MAE:"
            f" {avg_val_mae:.3f}°C, Acc: {avg_val_acc:.1f}%{best_mark}")

        scheduler.step(avg_val_loss)

if __name__ == "__main__": train()