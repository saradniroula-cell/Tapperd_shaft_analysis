 
import numpy as np
import matplotlib.pyplot as plt

def tapered_bar_analysis(L, d1, d2, E, P, n):

    # Element length
    le = L / n

    # Node coordinates
    x_nodes = np.linspace(0, L, n + 1)

    # Initialize Global Stiffness Matrix and Force Vector
    K_global = np.zeros((n + 1, n + 1))
    F_global = np.zeros(n + 1)

    # External force at free end
    F_global[-1] = P

    # Assemble global stiffness matrix
    for i in range(n):

        x_start = x_nodes[i]
        x_end = x_nodes[i + 1]
        x_mid = (x_start + x_end) / 2.0

        # Diameter at midpoint
        d_mid = d1 + (d2 - d1) * (x_mid / L)

        # Area at midpoint
        A_mid = (np.pi * d_mid**2) / 4.0

        # Element stiffness matrix
        k_element = (A_mid * E / le) * np.array([
            [1, -1],
            [-1, 1]
        ])

        # Assemble into global stiffness matrix
        K_global[i:i+2, i:i+2] += k_element

    # Apply boundary condition (fixed at node 0)
    K_active = K_global[1:, 1:]
    F_active = F_global[1:]

    # Solve for nodal displacements
    U_active = np.linalg.solve(K_active, F_active)

    # Full displacement vector
    U = np.zeros(n + 1)
    U[1:] = U_active

    # Return displacement at free end
    return U[-1]


# User Input

print("Enter the problem parameters:")

L = float(input("Length of bar, L (mm): "))
d1 = float(input("Diameter at fixed end, d1 (mm): "))
d2 = float(input("Diameter at free end, d2 (mm): "))
E = float(input("Young's Modulus, E (N/mm²): "))
P = float(input("Tensile Load, P (N): "))

# Analytical Solution

u_exact = (4 * P * L) / (np.pi * E * d1 * d2)


# Convergence Study

n_values = np.arange(1, 21)
fem_displacements = []

print("\nResults:")
print(f"{'Elements (n)':<15}{'FEM Disp (mm)':<18}{'Analytical Disp (mm)':<22}{'Error (%)':<10}")
print("-" * 70)

for n in n_values:

    u_fem = tapered_bar_analysis(L, d1, d2, E, P, n)

    fem_displacements.append(u_fem)

    error = abs(u_exact - u_fem) / u_exact * 100

    print(f"{n:<15}{u_fem:<18.6f}{u_exact:<22.6f}{error:<10.4f}")


# Plot Convergence

plt.figure(figsize=(8, 5))
plt.plot(n_values, fem_displacements, marker='o', label='FEM Solution')
plt.axhline(y=u_exact, linestyle='--', label='Analytical Solution')

plt.xlabel('Number of Elements (n)')
plt.ylabel('Displacement at Free End (mm)')
plt.title('Convergence of FEM Solution for a Tapered Bar')
plt.grid(True)
plt.legend()
plt.show() 
