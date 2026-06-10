# Tapperd_shaft_analysis


import numpy as np
import matplotlib.pyplot as plt

def tapered_bar_analysis(L, d1, d2, E, P, n):

    # Element length
    le = L / n
    
    # Node coordinates
    x_nodes = np.linspace(0, L, n + 1)
    
    # Initialize Global Stiffness Matrix (n+1 x n+1) and Force Vector
    K_global = np.zeros((n + 1, n + 1))
    F_global = np.zeros(n + 1)
    
    # External force at the free end (last node)
    F_global[-1] = P
    
    # Assemble global stiffness matrix
    for i in range(n):

        # Coordinates of the current element's nodes
        x_start = x_nodes[i]
        x_end = x_nodes[i+1]
        x_mid = (x_start + x_end) / 2.0
        
        # Linear interpolation for diameter at the midpoint
        d_mid = d1 + (d2 - d1) * (x_mid / L)
        
        # Cross-sectional area at the midpoint
        A_mid = (np.pi * d_mid**2) / 4.0
        
        # Element stiffness matrix
        k_element = (A_mid * E / le) * np.array([[1, -1], 
                                                 [-1, 1]])
        
        # Mapping element nodes to global degrees of freedom
        K_global[i:i+2, i:i+2] += k_element





    # Apply Boundary Conditions: Fixed at x = 0 (Node 0 displacement = 0)
    # We solve for active DOFs (from index 1 to n)

    K_active = K_global[1:, 1:]
    F_active = F_global[1:]
    
    # Solve for displacements at active nodes
    U_active = np.linalg.solve(K_active, F_active)
    
    # Full displacement vector including the fixed node
    U = np.zeros(n + 1)
    U[1:] = U_active
    
    # Return the displacement at the free end (last node)
    return U[-1]

#Problem Parameters 
L = 1000.0    # Length of the bar (mm)
d1 = 50.0     # Diameter at fixed end (mm)
d2 = 25.0     # Diameter at free end (mm)
E = 2e5       # Young's Modulus (N/mm^2 or MPa)
P = 50000.0   # Tensile load (N)

# Analytical Calculation
u_exact = (4 * P * L) / (np.pi * E * d1 * d2)

# Convergence Test (n = 1, 2, 3... up to 20)
n_values = np.arange(1, 21)
fem_displacements = []

print(f"{'Elements (n)':<15}{'FEM Disp (mm)':<18}{'Analytical Disp (mm)':<22}{'Error (%)':<10}")
print("-" * 68)

for n in n_values:
    u_fem = solve_tapered_bar_fem(L, d1, d2, E, P, n)
    fem_displacements.append(u_fem)
    error = abs(u_exact - u_fem) / u_exact * 100
    print(f"{n:<15}{u_fem:<18.6f}{u_exact:<22.6f}{error:<10.3f}")
