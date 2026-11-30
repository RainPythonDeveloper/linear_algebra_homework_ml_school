import matplotlib.pyplot as plt
import numpy as np


def make_image(rng, rows=200, cols=300, noise=0.1):
    x, y = np.meshgrid(np.linspace(0, 10, cols), np.linspace(0, 10, rows))
    return np.sin(x) * np.cos(y) + x / 10 + noise * rng.normal(size=(rows, cols))


def rank_k_approximation(U, s, Vt, k):
    return U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]


def storage_ratio(k, m, n):
    return k * (m + n + 1) / (m * n)


def main():
    rng = np.random.default_rng(0)
    A = make_image(rng)
    m, n = A.shape

    U, s, Vt = np.linalg.svd(A, full_matrices=False)

    plt.figure(figsize=(7, 4))
    plt.semilogy(np.arange(1, len(s) + 1), s, ".")
    plt.xlabel("i")
    plt.ylabel("singular value")
    plt.title("Singular values of A")

    ranks = [1, 5, 20, 50]
    figure, axes = plt.subplots(1, len(ranks) + 1, figsize=(18, 4))
    axes[0].imshow(A, cmap="gray")
    axes[0].set_title("original")

    print(f"{'k':>3}{'||A - A_k||':>14}{'sqrt(sum s^2)':>16}{'storage':>10}")
    for axis, k in zip(axes[1:], ranks):
        A_k = rank_k_approximation(U, s, Vt, k)
        error = np.linalg.norm(A - A_k)
        predicted_error = np.sqrt(np.sum(s[k:] ** 2))
        ratio = storage_ratio(k, m, n)
        print(f"{k:>3}{error:>14.4f}{predicted_error:>16.4f}{ratio:>10.3f}")

        axis.imshow(A_k, cmap="gray")
        axis.set_title(f"k = {k}")

    for axis in axes:
        axis.axis("off")
    figure.tight_layout()

    print("\n||A||_2 =", np.linalg.norm(A, 2), " sigma_1 =", s[0])
    print("||A||_2 == sigma_1:", np.isclose(np.linalg.norm(A, 2), s[0]))
    print("||A||_F^2 =", np.linalg.norm(A) ** 2, " sum sigma_i^2 =", np.sum(s ** 2))
    print("||A||_F^2 == sum sigma_i^2:", np.isclose(np.linalg.norm(A) ** 2, np.sum(s ** 2)))

    plt.show()


if __name__ == "__main__":
    main()
