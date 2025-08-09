import streamlit as st
import plotly.graph_objs as go
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations,
    implicit_multiplication_application, convert_xor
)
st.set_page_config(
    page_title="EqGraph",
    page_icon="📊",
    layout="wide"
)

# ========== Setup ==========
transformations = (standard_transformations + (implicit_multiplication_application, convert_xor))
x = sp.Symbol('x')
allowed_locals = {'x': x, 'e': sp.E}

# ========== Helper: Plot Data ==========
def sympy_plot_data(expr, var, x_min, x_max, num_points=500, jump_threshold=1e2):
    xs = np.linspace(x_min, x_max, num_points)
    f_num = sp.lambdify(var, expr, "numpy")
    ys = f_num(xs)

    dy = np.abs(np.diff(ys))
    jump_indices = np.where(dy > jump_threshold)[0]
    ys_with_nan = ys.copy()
    for idx in jump_indices:
        ys_with_nan[idx + 1] = np.nan

    return xs, ys_with_nan

def extract_floats_from_solution_set(sol):
    floats = []

    if isinstance(sol, sp.FiniteSet):
        floats = [float(s.evalf()) for s in sol if s.is_real]

    elif isinstance(sol, sp.Union):
        for subset in sol.args:
            floats += extract_floats_from_solution_set(subset)

    elif isinstance(sol, sp.Intersection):
        for subset in sol.args:
            floats += extract_floats_from_solution_set(subset)

    elif sol.is_empty:
        floats = []

    return sorted(set(floats))

# ========== Helper: Numeric Roots ==========
def find_real_roots_in_range(expr, var, x_min, x_max, samples=2000, tol=1e-12):
    f_num = sp.lambdify(var, expr, "numpy")
    xs = np.linspace(x_min, x_max, samples)
    ys = f_num(xs)

    roots = []
    for i in range(len(xs) - 1):
        x1, x2 = xs[i], xs[i + 1]
        y1, y2 = ys[i], ys[i + 1]

        if not np.isfinite(y1) or not np.isfinite(y2):
            continue

        if (abs(y1) < tol or abs(y2) < tol or y1 * y2 < 0):
            try:
                mid = (x1 + x2) / 2
                root = sp.nsolve(expr, var, mid, tol=tol, maxsteps=100)
                root_val = float(root)

                if x_min <= root_val <= x_max and not any(abs(root_val - r) < tol for r in roots):
                    roots.append(root_val)
            except:
                continue
    return sorted(roots)

# ========== Streamlit UI ==========
st.title("🔍 EqGraph")
st.markdown("### Enter an expression in terms of `x`, and specify a plotting range.")

# --- Input ---
expr_str = st.text_input("Enter expression in x", value="x**3 - 6*x**2 + 11*x - 6")

col1, col2 = st.columns(2)
with col1:
    x_min = st.number_input("x min", value=-10.0)
    x_max = st.number_input("x max", value=10.0)
with col2:
    y_min = st.number_input("y min", value=-10.0)
    y_max = st.number_input("y max", value=10.0)

num_points = st.slider("Sampling size", 100, 20000, 5000)

if st.button("Solve and Plot"):
    try:
        expr = sp.simplify(parse_expr(expr_str, transformations=transformations, local_dict=allowed_locals))

        # Try symbolic roots
        symbolic_sol = None
        try:
            symbolic_sol = sp.solveset(expr, x, domain=sp.S.Complexes)
        except:
            symbolic_sol = sp.solveset(expr, x, domain=sp.S.Reals)

        st.subheader("🧮 Simplified Expression")
        st.latex(sp.latex(expr))

        st.subheader("📐 Symbolic Roots")
        st.latex(sp.latex(sp.simplify(symbolic_sol)))

        # Plot data
        xs, ys = sympy_plot_data(expr, x, x_min, x_max, num_points=num_points)

        sol = sp.simplify(sp.solveset(expr, x, domain=sp.Interval(x_min,x_max)))        
        if not sol.is_empty:
            roots = extract_floats_from_solution_set(sol)
            if not roots:
                print("Couldn't extract roots. Numeric root finding started")
                roots = find_real_roots_in_range(expr, x, x_min, x_max, samples=num_points)            
                if not roots:
                    print("Couldn't find numeric roots. Try to find roots in f/f'")
                    try:
                        roots = find_real_roots_in_range(expr/sp.diff(expr, x), x, x_min, x_max, samples=num_points,tol=1e-6)
                    except:
                        pass
        else:
            roots = []

        st.subheader("📐 Numeric Real Roots In Range (not always correct)")
        st.latex(sp.latex(roots))

        st.subheader("📈 Function Plot")
        # Plot
        # Grey "outline" line - thicker and wider
        trace_outline = go.Scatter(
            x=xs,
            y=ys,
            mode='lines',
            line=dict(color='grey', width=3),  # thicker grey line as outline
            showlegend=False,
            hoverinfo='skip'
        )

        # Blue main line - thinner on top
        trace_main = go.Scatter(
            x=xs,
            y=ys,
            mode='lines',
            line=dict(color='blue', width=1),
            name=str(expr)
        )
        # Horizontal and vertical zero lines
        hline = go.Scatter(
            x=[x_min, x_max],
            y=[0, 0],
            mode='lines',
            line=dict(color='black', width=1),
            showlegend=False
        )
        vline = go.Scatter(
            x=[0, 0],
            y=[y_min, y_max],
            mode='lines',
            line=dict(color='black', width=1),
            showlegend=False
        )

        data = [trace_outline, trace_main, hline, vline]

        # Add roots as scatter points with labels
        if roots:
            trace_roots = go.Scatter(
            x=roots,
            y=[0]*len(roots),
            mode='markers+text',
            marker=dict(color='red', size=8),
            text=[f"{r:.4f}" for r in roots],
            textposition='bottom center',
            textfont=dict(color='red'),  # <-- This makes the labels red
            name='Roots'
            )
            data.append(trace_roots)

        layout = go.Layout(
        title=f"Plot of: {expr_str}",
        xaxis=dict(            
            title='x',
            dtick=1,
            range=[x_min, x_max],
            zeroline=True,          # show zero line on x-axis
            showline=True,          # show axis line
            linecolor='black',      # axis line color
            linewidth=1,
            showgrid=True,          # grid lines on
            gridcolor='lightgray',
            ticks='inside',        # ticks outside the axis line
            zerolinecolor='black',
        ),
        yaxis=dict(
            title='f(x)',
            dtick=1,
            range=[y_min, y_max],
            zeroline=True,
            showline=True,
            linecolor='black',
            linewidth=1,
            showgrid=True,
            gridcolor='lightgray',
            ticks='inside',
            zerolinecolor='black',
        ),
        legend=dict(x=0, y=1),
        hovermode='closest',
        width=1000,
        height=700,
        margin=dict(l=50, r=50, t=50, b=50),
        plot_bgcolor='white'
        )
        fig = go.Figure(data=data, layout=layout)
        st.plotly_chart(fig, use_container_width=False)

    except Exception as e:
        st.error(f"Error: {e}")
