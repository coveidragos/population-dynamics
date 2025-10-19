import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Define the initial density function. Adjust this function as needed.
def p0(a):
    return np.exp(-a)  # Example density function; replace with the given initial density

# Compute the initial conditions using the integrals provided
def compute_initial_conditions():
    # Compute the first initial condition 
    a_values = np.linspace(0, 50, 1000)
    P0 = np.trapz([p0(a) for a in a_values], dx=0.05)
    
    # Compute the second initial condition
    P0_0 = np.trapz([np.exp(-2 * a) * p0(a) for a in a_values], dx=0.05)
    
    # Compute the third initial condition
    P0_1 = np.trapz([a * np.exp(-2 * a) * p0(a) for a in a_values], dx=0.05)
    
    return P0, P0_0, P0_1

# Define the system of differential equations
def system(t, y):
    P, P0, P1 = y
    # Matrix elements based on the given system
    a11 = -1 - P**2
    a12 = np.exp(-P)
    a13 = (9/2) * np.exp(-P)
    a21 = 0
    a22 = -3 - P**2 + np.exp(-P)
    a23 = (9/2) * np.exp(-P)
    a31 = 0
    a32 = 1
    a33 = -3 - P**2
    
    # Compute derivatives
    dP = a11 * P + a12 * P0 + a13 * P1
    dP0 = a21 * P + a22 * P0 + a23 * P1
    dP1 = a31 * P + a32 * P0 + a33 * P1
    
    return [dP, dP0, dP1]

# Compute initial conditions
P0, P0_0, P0_1 = compute_initial_conditions()

# Initial conditions for the differential equations
initial_conditions = [P0, P0_0, P0_1]

# Time span for the solution
t_span = (0, 10)  # Solve from t=0 to t=10
t_eval = np.linspace(t_span[0], t_span[1], 500)  # Points to evaluate the solution

# Solve the system numerically
solution = solve_ivp(system, t_span, initial_conditions, t_eval=t_eval, method='RK45')

# Extract the solution
t = solution.t
P, P0_sol, P1 = solution.y

# Compute the net reproduction rate R1(P(t))
# R1(P(t)) = (exp(-P(t))/(3+P(t)**2)) + ((9/2)*exp(-P(t))/(3+P(t)**2)**2)
R1 = (np.exp(-P) / (3 + P**2)) + ((9/2) * np.exp(-P) / (3 + P**2)**2)

# Create a figure and plot P(t), P0(t) and P1(t) on the primary y-axis
fig, ax1 = plt.subplots(figsize=(12, 6))
ax1.plot(t, P, label="P(t)", color='blue')
ax1.plot(t, P0_sol, label="P0(t)", color='green')
ax1.plot(t, P1, label="P1(t)", color='red')
ax1.axhline(0, color='black', linestyle='--', label="Equilibrium (0, 0, 0)")
ax1.set_xlabel("Time (t)")
ax1.set_ylabel("Solution Values")
ax1.grid()

# Add a second y-axis for the net reproduction rate
ax2 = ax1.twinx()
ax2.plot(t, R1, label=r"$R_1(P(t))$", color='magenta', linestyle='--')
ax2.set_ylabel(r"$R_1(P(t))$")

# Combine legends from both axes
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper right')

plt.title("Solution of the Differential Equations and Net Reproduction Rate")
plt.show()
