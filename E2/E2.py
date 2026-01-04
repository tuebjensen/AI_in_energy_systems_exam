# Adapted from notebook at https://benmoseley.blog/my-research/so-what-is-a-physics-informed-neural-network/

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

d, w0 = 2, 20
mu, k = 2 * d, w0**2


def plot_result(x, y, x_data, y_data, yh, epochs, filename, xp=None):
    plt.figure(figsize=(8, 4))
    plt.plot(x, y, color="grey", linewidth=2, alpha=0.8, label="Exact solution")
    plt.plot(
        x,
        yh,
        color="tab:blue",
        linewidth=4,
        alpha=0.8,
        label="Neural network prediction",
    )
    plt.scatter(
        x_data, y_data, s=60, color="tab:orange", alpha=0.4, label="Training data"
    )
    if xp is not None:
        plt.scatter(
            xp,
            -0 * torch.ones_like(xp),
            s=60,
            color="tab:green",
            alpha=0.4,
            label="Physics loss training locations",
        )
    l = plt.legend(loc=(1.01, 0.34), frameon=False, fontsize="large")
    plt.setp(l.get_texts(), color="k")
    plt.xlim(-0.05, 1.05)
    plt.ylim(-1.1, 1.1)
    plt.text(1.065, 0.7, "Training step: %i" % (epochs), fontsize="xx-large", color="k")
    plt.axis("off")
    plt.savefig(filename, bbox_inches="tight", dpi=300)
    plt.close()


def oscillator(d, w0, x):
    """Defines the analytical solution to the 1D underdamped harmonic oscillator problem.
    Equations taken from: https://beltoforion.de/en/harmonic_oscillator/"""
    assert d < w0
    w = np.sqrt(w0**2 - d**2)
    phi = np.arctan(
        -d / w
    )  # phi is the phase angle, please refer to https://beltoforion.de/en/harmonic_oscillator/.
    A = 1 / (2 * np.cos(phi))
    cos = torch.cos(phi + w * x)
    sin = torch.sin(phi + w * x)
    exp = torch.exp(-d * x)
    y = exp * 2 * A * cos
    return y


class FCN(nn.Module):
    "Defines a connected network"

    def __init__(self, N_INPUT, N_OUTPUT, N_HIDDEN, N_LAYERS):
        super().__init__()
        activation = nn.Tanh
        self.fcs = nn.Sequential(*[nn.Linear(N_INPUT, N_HIDDEN), activation()])
        self.fch = nn.Sequential(
            *[
                nn.Sequential(*[nn.Linear(N_HIDDEN, N_HIDDEN), activation()])
                for _ in range(N_LAYERS - 1)
            ]
        )
        self.fce = nn.Linear(N_HIDDEN, N_OUTPUT)

    def forward(self, x):
        x = self.fcs(x)
        x = self.fch(x)
        x = self.fce(x)
        return x


def physics_loss(model, x_physics):
    yhp = model(x_physics)
    dx = torch.autograd.grad(yhp, x_physics, torch.ones_like(yhp), create_graph=True)[
        0
    ]  # computes dy/dx
    dx2 = torch.autograd.grad(dx, x_physics, torch.ones_like(dx), create_graph=True)[
        0
    ]  # computes d^2y/dx^2
    physics = (
        dx2 + mu * dx + k * yhp
    )  # computes the residual of the 1D harmonic oscillator differential equation
    return torch.mean(physics**2)


def train_and_evaluate(
    hidden_layers,
    hidden_neurons,
    data_density,
    physics_weight,
    epochs,
    filename,
):
    x = torch.linspace(0, 1, 500).view(-1, 1)
    y = oscillator(d, w0, x).view(-1, 1)

    x_data = x[0:200:data_density]
    y_data = y[0:200:data_density]
    x_physics = torch.linspace(0, 1, 30).view(-1, 1).requires_grad_(True)

    model = FCN(1, 1, hidden_neurons, hidden_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in tqdm(range(epochs), desc=f"Training {filename}", total=epochs):
        optimizer.zero_grad()

        y_pred = model(x_data)
        data_loss = torch.mean((y_data - y_pred) ** 2)
        p_loss = 0.0
        if physics_weight > 0:
            p_loss = physics_weight * physics_loss(model, x_physics)

        loss = data_loss + p_loss
        loss.backward()
        optimizer.step()

    yh = model(x).detach()
    x_physics = x_physics.detach()
    plot_result(
        x,
        y,
        x_data,
        y_data,
        yh,
        epochs,
        filename,
        xp=x_physics if physics_weight > 0 else None,
    )


def main():
    torch.manual_seed(123)
    os.makedirs("results", exist_ok=True)
    configs = [
        {
            "hidden_layers": 3,
            "hidden_neurons": 16,
            "data_density": 20,
            "physics_weight": 0,
            "epochs": 1000,
            "filename": "results/mlp_16_3.pdf",
        },
        {
            "hidden_layers": 3,
            "hidden_neurons": 32,
            "data_density": 20,
            "physics_weight": 0,
            "epochs": 1000,
            "filename": "results/mlp_32_3.pdf",
        },
        {
            "hidden_layers": 6,
            "hidden_neurons": 32,
            "data_density": 20,
            "physics_weight": 0,
            "epochs": 1000,
            "filename": "results/mlp_32_6.pdf",
        },
        {
            "hidden_layers": 6,
            "hidden_neurons": 64,
            "data_density": 20,
            "physics_weight": 0,
            "epochs": 1000,
            "filename": "results/mlp_64_6.pdf",
        },
        {
            "hidden_layers": 3,
            "hidden_neurons": 32,
            "data_density": 20,
            "physics_weight": 1e-4,
            "epochs": 18000,
            "filename": "results/pinn_32_3.pdf",
        },
        {
            "hidden_layers": 3,
            "hidden_neurons": 32,
            "data_density": 20,
            "physics_weight": 1e-2,
            "epochs": 18000,
            "filename": "results/pinn_32_3_high_weight.pdf",
        },
        {
            "hidden_layers": 3,
            "hidden_neurons": 32,
            "data_density": 20,
            "physics_weight": 1e-6,
            "epochs": 18000,
            "filename": "results/pinn_32_3_low_weight.pdf",
        },
        {
            "hidden_layers": 3,
            "hidden_neurons": 32,
            "data_density": 5,
            "physics_weight": 0.0,
            "epochs": 500,
            "filename": "results/mlp_32_3_more_data.pdf",
        },
        {
            "hidden_layers": 3,
            "hidden_neurons": 32,
            "data_density": 5,
            "physics_weight": 1e-4,
            "epochs": 12000,
            "filename": "results/pinn_32_3_more_data.pdf",
        },
    ]

    for config in configs:
        train_and_evaluate(
            hidden_layers=config["hidden_layers"],
            hidden_neurons=config["hidden_neurons"],
            data_density=config["data_density"],
            physics_weight=config["physics_weight"],
            epochs=config["epochs"],
            filename=config["filename"],
        )


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "text.usetex": True,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"],
        }
    )
    main()
