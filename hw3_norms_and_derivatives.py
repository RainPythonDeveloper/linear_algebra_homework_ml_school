import matplotlib.pyplot as plt
import numpy as np


def sigmoid(t):
    return 1 / (1 + np.exp(-t))


def numerical_jacobian(F, x, h=1e-6):
    x = np.asarray(x, dtype=float)
    columns = []
    for j in range(len(x)):
        e_j = np.zeros_like(x)
        e_j[j] = 1.0
        columns.append((np.atleast_1d(F(x + h * e_j)) - np.atleast_1d(F(x - h * e_j))) / (2 * h))
    return np.column_stack(columns)


def F_7a(v):
    x, y = v
    return np.array([x + y ** 2, x * y])


def DF_7a(v):
    x, y = v
    return np.array([[1.0, 2 * y], [y, x]])


W = np.array([[1.0, 2.0], [-1.0, 1.0]])
b = np.array([-3.0, 0.0])


def f_7c(x):
    return sigmoid(W @ x + b)


def Df_7c(x):
    s = sigmoid(W @ x + b)
    return np.diag(s * (1 - s)) @ W


def loss_8c(w, x, y):
    return (sigmoid(w @ x) - y) ** 2


def gradient_8c(w, x, y):
    p = sigmoid(w @ x)
    return 2 * (p - y) * p * (1 - p) * x


def plot_unit_circles(axis):
    theta = np.linspace(0, 2 * np.pi, 1000)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    corners_1 = np.array([[1, 0], [0, 1], [-1, 0], [0, -1], [1, 0]])
    corners_inf = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1], [1, 1]])

    axis.plot(corners_1[:, 0], corners_1[:, 1], label="||x||_1 = 1")
    axis.plot(circle[:, 0], circle[:, 1], label="||x||_2 = 1")
    axis.plot(corners_inf[:, 0], corners_inf[:, 1], label="||x||_inf = 1")
    axis.axhline(0, color="gray", linewidth=0.5)
    axis.axvline(0, color="gray", linewidth=0.5)
    axis.set_aspect("equal")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3)
    axis.set_title("unit circles in R^2")


def part_a(axis):
    plot_unit_circles(axis)

    theta = np.arange(10_000) * 2 * np.pi / 10_000
    U = np.column_stack([np.cos(theta), np.sin(theta)])
    norm_1 = np.abs(U).sum(axis=1)
    norm_inf = np.abs(U).max(axis=1)

    print("(a) 10 000 unit vectors u = (cos t, sin t), so ||u||_2 = 1")
    print(f"    ||u||_1:   min = {norm_1.min():.10f}   max = {norm_1.max():.10f}")
    print(f"    best constants: 1 and sqrt(2) = {np.sqrt(2):.10f}")
    print(f"    ||u||_inf: min = {norm_inf.min():.10f}   max = {norm_inf.max():.10f}")
    print(f"    best constants: 1/sqrt(2) = {1 / np.sqrt(2):.10f} and 1")
    print(f"    min ||u||_1 attained at t = {theta[np.argmin(norm_1)]:.4f}, "
          f"max at t = {theta[np.argmax(norm_1)]:.4f} (pi/4 = {np.pi / 4:.4f})")
    print(f"    min ||u||_inf attained at t = {theta[np.argmin(norm_inf)]:.4f}, "
          f"max at t = {theta[np.argmax(norm_inf)]:.4f}")


def part_b():
    rng = np.random.default_rng(0)

    print("\n(b) numerical_jacobian with central differences, h = 1e-6")
    print("    Problem 7(a), DF(1, 2):")
    print(DF_7a(np.array([1.0, 2.0])))
    print(numerical_jacobian(F_7a, [1.0, 2.0]))

    errors_7a = [np.abs(numerical_jacobian(F_7a, v) - DF_7a(v)).max()
                 for v in rng.normal(size=(5, 2))]
    errors_7c = [np.abs(numerical_jacobian(f_7c, v) - Df_7c(v)).max()
                 for v in rng.normal(size=(5, 2))]
    errors_8c = []
    for _ in range(5):
        w, x = rng.normal(size=2), rng.normal(size=2)
        numerical = numerical_jacobian(lambda w_: loss_8c(w_, x, 1.0), w).ravel()
        errors_8c.append(np.abs(numerical - gradient_8c(w, x, 1.0)).max())

    print(f"    Problem 7(a), largest absolute error at 5 random points: {max(errors_7a):.2e}")
    print(f"    Problem 7(c), largest absolute error at 5 random points: {max(errors_7c):.2e}")
    print(f"    Problem 8(c), largest absolute error at 5 random (w, x): {max(errors_8c):.2e}")

    x = np.array([1.0, 1.0])
    print("    Problem 7(c), Df(1, 1) =")
    print(Df_7c(x))
    print(f"    det Df(1, 1) = {np.linalg.det(Df_7c(x)):.6f}")
    w, x = np.array([1.0, -0.5]), np.array([1.0, 2.0])
    print(f"    Problem 8(c), grad L at w = (1, -0.5), x = (1, 2), y = 1: {gradient_8c(w, x, 1.0)}")


def part_c(axis):
    u = lambda x: x ** 3
    exact = 3.0
    h = 10.0 ** -np.arange(1, 13)
    forward_errors = np.abs((u(1 + h) - u(1)) / h - exact)
    central_errors = np.abs((u(1 + h) - u(1 - h)) / (2 * h) - exact)

    print("\n(c) u(x) = x^3 at x = 1, u'(1) = 3")
    print(f"{'h':>10}{'forward error':>18}{'central error':>18}")
    for h_i, forward_error, central_error in zip(h, forward_errors, central_errors):
        print(f"{h_i:>10.0e}{forward_error:>18.3e}{central_error:>18.3e}")

    forward_slope = np.polyfit(np.log10(h[:4]), np.log10(forward_errors[:4]), 1)[0]
    central_slope = np.polyfit(np.log10(h[:3]), np.log10(central_errors[:3]), 1)[0]
    print(f"    slope for large h: forward {forward_slope:.3f} (Prop. 2.9: 1), "
          f"central {central_slope:.3f} (Prop. 2.9: 2)")
    print(f"    smallest forward error at h = {h[np.argmin(forward_errors)]:.0e}, "
          f"smallest central error at h = {h[np.argmin(central_errors)]:.0e}")

    axis.loglog(h, forward_errors, "o-", label="forward difference")
    axis.loglog(h, central_errors, "s-", label="central difference")
    axis.loglog(h, 3 * h, "--", color="gray", label="3h (slope 1)")
    axis.loglog(h, h ** 2, ":", color="gray", label="h^2 (slope 2)")
    axis.loglog(h, np.finfo(float).eps / h, "-.", color="black", label="eps / h (round-off)")
    axis.set_ylim(1e-12, 1e1)
    axis.set_xlabel("h")
    axis.set_ylabel("absolute error")
    axis.legend()
    axis.set_title("errors of difference quotients for u(x) = x^3 at x = 1")


def main():
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    part_a(axes[0])
    part_b()
    part_c(axes[1])
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
