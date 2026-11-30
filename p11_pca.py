import matplotlib.pyplot as plt
import numpy as np


def center(X):
    return X - X.mean(axis=0)


def covariance_matrix(X):
    return X.T @ X / len(X)


def principal_components_eigh(X):
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix(X))
    order = np.argsort(eigenvalues)[::-1]
    return eigenvalues[order], eigenvectors[:, order]


def principal_components_svd(X):
    _, singular_values, Vt = np.linalg.svd(X, full_matrices=False)
    return singular_values, Vt.T


def same_directions(Q1, Q2):
    return np.allclose(np.abs(Q1.T @ Q2), np.eye(Q1.shape[1]))


def project_onto(X, direction):
    return np.outer(X @ direction, direction)


def main():
    rng = np.random.default_rng(0)

    C = np.array([[3.0, 1.5], [1.5, 1.0]])
    X = center(rng.multivariate_normal([2, -1], C, size=500))
    N = len(X)

    eigenvalues, eigenvectors = principal_components_eigh(X)
    singular_values, right_singular_vectors = principal_components_svd(X)

    print("eigenvalues of S:", eigenvalues)
    print("sigma_i^2 / N:   ", singular_values ** 2 / N)
    print("lambda_i == sigma_i^2 / N:", np.allclose(eigenvalues, singular_values ** 2 / N))
    print("eigenvectors of S agree with right singular vectors:",
          same_directions(eigenvectors, right_singular_vectors))

    C_eigenvalues, C_eigenvectors = np.linalg.eigh(C)
    C_eigenvectors = C_eigenvectors[:, np.argsort(C_eigenvalues)[::-1]]
    print("\neigenvalues of C:", np.sort(C_eigenvalues)[::-1])
    print("principal components:")
    print(eigenvectors)
    print("eigenvectors of C:")
    print(C_eigenvectors)
    print("|cos| of angles between them:", np.abs(np.sum(eigenvectors * C_eigenvectors, axis=0)))

    explained = eigenvalues[0] / eigenvalues.sum()
    print(f"\nfirst principal component explains {explained:.1%} of the variance")

    first_direction = eigenvectors[:, 0]
    projected = project_onto(X, first_direction)
    reconstruction_error = np.mean(np.sum((X - projected) ** 2, axis=1))
    print("average reconstruction error:", reconstruction_error)
    print("lambda_2:", eigenvalues[1])
    print("error == lambda_2:", np.isclose(reconstruction_error, eigenvalues[1]))

    figure, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].scatter(X[:, 0], X[:, 1], s=5, alpha=0.5)
    for eigenvalue, direction, color in zip(eigenvalues, eigenvectors.T, ["red", "green"]):
        end = np.sqrt(eigenvalue) * direction
        axes[0].annotate("", xy=end, xytext=(0, 0),
                         arrowprops=dict(arrowstyle="->", color=color, linewidth=2))
    axes[0].set_aspect("equal")
    axes[0].set_title("data and principal directions scaled by sqrt(lambda_i)")

    axes[1].scatter(X[:, 0], X[:, 1], s=5, alpha=0.3, label="data")
    axes[1].scatter(projected[:, 0], projected[:, 1], s=5, color="red", label="projection")
    axes[1].set_aspect("equal")
    axes[1].legend()
    axes[1].set_title("projection onto the first principal component")

    X_10 = rng.normal(size=(500, 2)) @ rng.normal(size=(2, 10))
    X_10 = center(X_10 + 0.05 * rng.normal(size=(500, 10)))
    eigenvalues_10, _ = principal_components_eigh(X_10)
    print("\neigenvalues of the 10-dimensional covariance matrix:")
    print(eigenvalues_10)

    axes[2].semilogy(np.arange(1, 11), eigenvalues_10, "o-")
    axes[2].set_xticks(np.arange(1, 11))
    axes[2].set_xlabel("i")
    axes[2].set_title("eigenvalues of the covariance matrix in R^10")

    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
