# Adapted from https://github.com/pnnl/neuromancer/blob/develop/examples/parametric_programming/Part_3_pNLP.py

import os
import time

import casadi
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import neuromancer.slim as slim
import numpy as np
import torch
import torch.nn as nn
from neuromancer.constraint import variable
from neuromancer.dataset import DictDataset
from neuromancer.loss import PenaltyLoss
from neuromancer.modules import blocks
from neuromancer.problem import Problem
from neuromancer.system import Node
from neuromancer.trainer import Callback, Trainer


class LossHistory(Callback):
    def __init__(self):
        super().__init__()
        self.train_losses = []
        self.dev_losses = []

    def end_epoch(self, trainer, output):
        self.train_losses.append(output[f"mean_{trainer.train_metric}"].item())
        self.dev_losses.append(output[f"mean_{trainer.dev_metric}"].item())


def plot_loss_history(train_losses, dev_losses, obj_fun):
    plt.figure(figsize=(8, 6))
    plt.plot(train_losses, label="Training Loss")
    plt.plot(dev_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.yscale("log")
    plt.title(f"Training and Validation Loss History for {obj_fun}")
    plt.legend()
    plt.grid(alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"results/loss_history_{obj_fun}.pdf")
    plt.close()


def visualize_training_data(p_train, p_dev, p_low, p_high):
    plt.figure(figsize=(8, 6))
    plt.hist(
        p_train.numpy(),
        bins=50,
        alpha=0.33,
        label="Training data",
        density=True,
        color="blue",
    )
    plt.hist(
        p_dev.numpy(),
        bins=50,
        alpha=0.33,
        label="Validation data",
        density=True,
        color="green",
    )

    plt.title("Distribution of parameter p in datasets")
    plt.xlabel("p")
    plt.ylabel("Density")
    plt.axvline(p_low, color="red", linestyle="--", label="Boundaries")
    plt.axvline(p_high, color="red", linestyle="--")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.5)
    plt.tight_layout()
    plt.savefig("results/training_data_distribution.pdf")
    plt.close()


def main():
    os.makedirs("results", exist_ok=True)
    obj_fun = "Rosenbrock"  # Rosenbrock or Himelblau
    n_hidden = 128
    n_layers = 6
    data_seed = 408
    epochs = 1000
    lr = 0.001
    patience = 100
    warmup = 100
    Q_loss = 1.0
    Q_con = 100.0
    n_samples = 5000
    p_low = 0.5
    p_high = 6.0

    np.random.seed(data_seed)
    torch.manual_seed(data_seed)

    p_train = torch.FloatTensor(n_samples, 1).uniform_(p_low, p_high)
    p_dev = torch.FloatTensor(n_samples, 1).uniform_(p_low, p_high)
    p_test = torch.FloatTensor(n_samples, 1).uniform_(p_low, p_high)
    visualize_training_data(p_train, p_dev, p_low, p_high)

    train_data = DictDataset({"p": p_train}, name="train")
    dev_data = DictDataset({"p": p_dev}, name="dev")
    test_data = DictDataset({"p": p_test}, name="test")

    train_loader = torch.utils.data.DataLoader(
        train_data, batch_size=1024, collate_fn=train_data.collate_fn, shuffle=True
    )
    dev_loader = torch.utils.data.DataLoader(
        dev_data, batch_size=1024, collate_fn=dev_data.collate_fn, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        test_data, batch_size=1024, collate_fn=test_data.collate_fn, shuffle=True
    )

    # Input: 1 (parameter p), Output: 2 (x, y)
    func = blocks.MLP(
        insize=1,
        outsize=2,
        linear_map=slim.maps["linear"],
        nonlin=nn.ReLU,
        hsizes=[n_hidden] * n_layers,
    )

    # Maps 'p' -> 'x' (where 'x' output contains both x and y variables)
    sol_map = Node(func, ["p"], ["x"], name="map")

    x_sym = variable("x")[:, [0]]
    y_sym = variable("x")[:, [1]]
    p_sym = variable("p")

    # Objective Functions Dictionary
    obj_options = {
        "Rosenbrock": (1 - x_sym) ** 2 + (y_sym - x_sym**2) ** 2,
        "Himelblau": (x_sym**2 + y_sym - 11) ** 2 + (x_sym + y_sym**2 - 7) ** 2,
    }

    f_sym = obj_options[obj_fun]
    obj = f_sym.minimize(weight=Q_loss, name="obj")

    # Define Constraints (p/2)^2 <= x^2 + y^2 <= p^2 AND x >= y
    con_1 = Q_con * (x_sym >= y_sym)
    con_2 = Q_con * ((p_sym / 2) ** 2 <= x_sym**2 + y_sym**2)
    con_3 = Q_con * (x_sym**2 + y_sym**2 <= p_sym**2)

    con_1.name = "c1"
    con_2.name = "c2"
    con_3.name = "c3"

    # Build Problem
    loss = PenaltyLoss([obj], [con_1, con_2, con_3])
    problem = Problem([sol_map], loss)

    print("Training Neuromancer")
    optimizer = torch.optim.AdamW(problem.parameters(), lr=lr)
    loss_history = LossHistory()
    trainer = Trainer(
        problem,
        train_loader,
        dev_loader,
        test_loader,
        optimizer,
        epochs=epochs,
        patience=patience,
        warmup=warmup,
        callback=loss_history,
        train_metric="train_loss",
        eval_metric="dev_loss",
        test_metric="test_loss",
    )
    t_start_train = time.perf_counter()
    best_model = trainer.train()
    problem.load_state_dict(best_model)
    train_time = time.perf_counter() - t_start_train
    print(f"Training time: {train_time:.2f} seconds")
    plot_loss_history(loss_history.train_losses, loss_history.dev_losses, obj_fun)

    opti = casadi.Opti()
    x_cas = opti.variable()
    y_cas = opti.variable()
    p_cas = opti.parameter()

    cas_objs = {
        "Rosenbrock": (1 - x_cas) ** 2 + (y_cas - x_cas**2) ** 2,
        "Himelblau": (x_cas**2 + y_cas - 11) ** 2 + (x_cas + y_cas**2 - 7) ** 2,
    }

    opti.minimize(cas_objs[obj_fun])

    opti.subject_to(x_cas >= y_cas)
    opti.subject_to((p_cas / 2) ** 2 <= x_cas**2 + y_cas**2)
    opti.subject_to(x_cas**2 + y_cas**2 <= p_cas**2)

    p_options = {"print_time": False, "verbose": False}
    s_options = {"print_level": 0}

    opti.solver("ipopt", p_options, s_options)

    n_steps = 1000
    p_values = np.linspace(p_low, p_high, n_steps)
    casadi_results = {"x": [], "y": [], "p": []}
    neuromancer_seq_results = {"x": [], "y": [], "p": []}
    neuromancer_batch_results = {"x": [], "y": [], "p": []}

    t_start_casadi = time.perf_counter()
    for p_val in p_values:
        opti.set_value(p_cas, p_val)
        sol = opti.solve()
        casadi_results["x"].append(sol.value(x_cas))
        casadi_results["y"].append(sol.value(y_cas))
        casadi_results["p"].append(p_val)
    casadi_time = time.perf_counter() - t_start_casadi

    t_start_nm_sequential = time.perf_counter()
    with torch.no_grad():
        for p_val in p_values:
            input_sample = {
                "p": torch.tensor([[p_val]], dtype=torch.float32),
                "name": "test",
            }
            out = problem(input_sample)
            neuromancer_seq_results["x"].append(out["test_x"][0, 0].detach().numpy())
            neuromancer_seq_results["y"].append(out["test_x"][0, 1].detach().numpy())
            neuromancer_seq_results["p"].append(p_val)

    nm_sequential_time = time.perf_counter() - t_start_nm_sequential

    t_start_nm_batch = time.perf_counter()
    with torch.no_grad():
        p_tensor = torch.tensor(p_values, dtype=torch.float32).unsqueeze(1)
        input_sample = {"p": p_tensor, "name": "test"}
        out = problem(input_sample)
        for i in range(n_steps):
            neuromancer_batch_results["x"].append(out["test_x"][i, 0].detach().numpy())
            neuromancer_batch_results["y"].append(out["test_x"][i, 1].detach().numpy())
            neuromancer_batch_results["p"].append(p_values[i])

    nm_batch_time = time.perf_counter() - t_start_nm_batch

    print(f"CasADi time for {n_steps} solves: {casadi_time:.4f} seconds")
    print(
        f"NeuroMANCER Sequential time for {n_steps} solves: {nm_sequential_time:.4f} seconds"
    )
    print(f"NeuroMANCER Batch time for {n_steps} solves: {nm_batch_time:.4f} seconds")

    res_x_cas = np.array(casadi_results["x"])
    res_y_cas = np.array(casadi_results["y"])
    res_p_cas = np.array(casadi_results["p"])

    res_x_nm = np.array(neuromancer_seq_results["x"])
    res_y_nm = np.array(neuromancer_seq_results["y"])
    res_p_nm = np.array(neuromancer_seq_results["p"])

    if obj_fun == "Rosenbrock":
        cost_cas = (1 - res_x_cas) ** 2 + (res_y_cas - res_x_cas**2) ** 2
        cost_nm = (1 - res_x_nm) ** 2 + (res_y_nm - res_x_nm**2) ** 2
    elif obj_fun == "Himelblau":
        cost_cas = (res_x_cas**2 + res_y_cas - 11) ** 2 + (
            res_x_cas + res_y_cas**2 - 7
        ) ** 2
        cost_nm = (res_x_nm**2 + res_y_nm - 11) ** 2 + (res_x_nm + res_y_nm**2 - 7) ** 2

    plt.figure(figsize=(16, 6))
    plt.suptitle(f"Parametric Solution Comparison for {obj_fun} pNLP")
    plt.subplot(1, 3, 1)
    plt.plot(
        res_p_cas,
        res_x_cas,
        "k-",
        label="CasADi x",
    )
    plt.plot(
        res_p_nm,
        res_x_nm,
        "r--",
        label="NeuroMANCER x",
    )
    plt.xlabel("p")
    plt.ylabel("x")
    plt.title("Predictions of x from p")
    plt.legend()
    plt.grid(alpha=0.5)
    plt.subplot(1, 3, 2)
    plt.plot(
        res_p_cas,
        res_y_cas,
        "k-",
        label="CasADi y",
    )
    plt.plot(
        res_p_nm,
        res_y_nm,
        "r--",
        label="NeuroMANCER y",
    )
    plt.xlabel("p")
    plt.ylabel("y")
    plt.title("Predictions of y from p")
    plt.legend()
    plt.grid(alpha=0.5)
    plt.subplot(1, 3, 3)
    plt.plot(
        res_p_cas,
        cost_cas,
        "k-",
        label="CasADi Cost",
    )
    plt.plot(
        res_p_nm,
        cost_nm,
        "r--",
        label="NeuroMANCER Cost",
    )
    plt.xlabel("p")
    plt.ylabel("Cost")
    plt.title("Objective Function Value vs p")
    plt.legend()
    plt.grid(alpha=0.5)
    plt.tight_layout()
    plt.savefig(f"results/parametric_solution_{obj_fun}.pdf")
    plt.close()

    print("Checking constraint satifaction")

    viol_outer = np.maximum(0, res_x_nm**2 + res_y_nm**2 - res_p_nm**2)
    viol_inner = np.maximum(0, (res_p_nm / 2) ** 2 - (res_x_nm**2 + res_y_nm**2))
    viol_line = np.maximum(0, res_y_nm - res_x_nm)

    total_viol = viol_outer + viol_inner + viol_line

    print(f"Max constraint violation: {np.max(total_viol):.6f}")
    print(f"Mean constraint violation: {np.mean(total_viol):.6f}")

    plt.figure(figsize=(8, 6))
    plt.plot(res_p_nm, viol_outer, label="Outer Circle Violation", alpha=0.7)
    plt.plot(res_p_nm, viol_inner, label="Inner Circle Violation", alpha=0.7)
    plt.plot(res_p_nm, viol_line, label="Line Violation", alpha=0.7)
    plt.fill_between(
        res_p_nm, total_viol, color="gray", alpha=0.3, label="Total Violation"
    )

    plt.xlabel("p")
    plt.ylabel("Constraint Violation")
    plt.title("Constraint Violation analysis")
    plt.legend()
    plt.grid(alpha=0.5)
    plt.yscale("log")
    plt.ylim(bottom=1e-7)
    plt.tight_layout()
    plt.savefig(f"results/constraint_violation_{obj_fun}.pdf")
    plt.close()

    plt.figure(figsize=(8, 8))
    theta = np.linspace(0, 2 * np.pi, 200)
    plt.plot(
        np.cos(theta),
        np.sin(theta),
        "r--",
        label="Normalized outer circle constraint",
        alpha=0.7,
    )
    plt.plot(
        0.5 * np.cos(theta),
        0.5 * np.sin(theta),
        "r--",
        label="Normalized inner circle constraint",
        alpha=0.7,
    )
    plt.plot(
        [-1.1, 1.1], [-1.1, 1.1], "r--", label="Normalized line constraint", alpha=0.7
    )
    plt.scatter(
        res_x_cas / res_p_cas,
        res_y_cas / res_p_cas,
        c="black",
        s=10,
        label="CasADi path (normalized)",
        alpha=0.5,
    )
    plt.scatter(
        res_x_nm / res_p_nm,
        res_y_nm / res_p_nm,
        c=res_p_nm,
        cmap="viridis",
        s=10,
        label="NeuroMANCER path (normalized)",
        alpha=0.5,
    )
    plt.colorbar(label="p value")

    plt.xlabel("x / p")
    plt.ylabel("y / p")
    plt.title("Constraint Satisfaction in Normalized Coordinates")
    plt.legend()
    plt.grid(alpha=0.5)
    plt.axis("equal")
    plt.xlim(-1.1, 1.1)
    plt.ylim(-1.1, 1.1)
    plt.tight_layout()
    plt.savefig(f"results/constraint_satisfaction_normalized_{obj_fun}.pdf")
    plt.close()

    with open(f"results/{obj_fun}_details.txt", "w") as f:
        f.write(f"CasADi Time: {casadi_time:.4f} seconds\n")
        f.write(f"NeuroMANCER Sequential Time: {nm_sequential_time:.4f} seconds\n")
        f.write(f"NeuroMANCER Batch Time: {nm_batch_time:.4f} seconds\n")
        f.write(f"Training Time: {train_time:.4f} seconds\n")
        f.write(f"Violation Max: {np.max(total_viol):.12f}\n")
        f.write(f"Violation Mean: {np.mean(total_viol):.12f}\n")


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
        }
    )
    main()
