### Step 1: Data Loading and Initial Exploration

Your first task is to load the raw data and perform an initial inspection to understand its structure and content.

1.  **Load Data**: Load the `system.npy` file located at `/Users/fvillaescusa/Library/CloudStorage/Dropbox/Denario/Arizona/data/system.npy` into a NumPy array.
2.  **Verify Dimensions**: Confirm the shape of the loaded array is `(10, 4, 128, 128, 128)`.
3.  **Assign Variables**: Based on the data description, the second index corresponds to different variables. Assign these to meaningful names:
    *   Index 0: `velocity_x` (v_x)
    *   Index 1: `velocity_y` (v_y)
    *   Index 2: `velocity_z` (v_z)
    *   Index 3: `density` (rho)
4.  **Initial Spatial Visualization**:
    *   **Plotting**: For the first time slice (t=0) and the last time slice (t=9), create 2D contour plots or heatmaps. Specifically, visualize the `density` and `velocity_x` fields on an x-y plane. Choose a central z-slice (e.g., `z = L/2`, which corresponds to index 64 for a 128-grid). These plots will give us a qualitative understanding of the spatial distribution of the fields and their evolution over the entire simulation duration.

### Step 2: Global Statistical Analysis and Temporal Trends

Next, we need to quantify the overall behavior of the system over time and understand the distribution of our variables.

1.  **Spatial Statistics over Time**: For each of the four variables (`density`, `velocity_x`, `velocity_y`, `velocity_z`):
    *   Calculate the spatial mean across the entire 128x128x128 grid for *each* of the 10 time slices.
    *   Calculate the spatial standard deviation across the entire 128x128x128 grid for *each* of the 10 time slices.
    *   **Plotting**: Plot these spatial means as a function of time.
    *   **Plotting**: Plot these spatial standard deviations as a function of time. These plots will reveal the global temporal evolution of the system's average state and its variability.
2.  **Variable Histograms**:
    *   **Plotting**: For the first time slice (t=0) and the last time slice (t=9), generate histograms for each of the four variables. Flatten the 3D spatial data for each variable at these time steps to create the histograms. This will show us the distribution of values for each field at the beginning and end of the simulation.

### Step 3: Calculation of Spatial Derivatives

To discover differential equations, we need to compute spatial derivatives. Given the periodic box, we must use finite difference methods with periodic boundary conditions.

1.  **Define Grid Spacing**: Given `L = 1` and `N = 128` spatial points, the grid spacing is `Delta x = Delta y = Delta z = L / N = 1/128`.
2.  **First Spatial Derivatives**: For each variable (`density`, `velocity_x`, `velocity_y`, `velocity_z`) and for each time slice:
    *   Compute the first derivatives with respect to x, y, and z. Use a central difference scheme. For a field $\phi$ and grid spacing $\Delta x$, $\frac{\partial \phi}{\partial x}(i) \approx \frac{\phi(i+1) - \phi(i-1)}{2\Delta x}$. Implement periodic boundary conditions using appropriate indexing (e.g., `numpy.roll` or modulo arithmetic).
3.  **Second Spatial Derivatives (Laplacian Components)**: For each variable and time slice:
    *   Compute the second derivatives with respect to x, y, and z. Use a central difference scheme: $\frac{\partial^2 \phi}{\partial x^2}(i) \approx \frac{\phi(i+1) - 2\phi(i) + \phi(i-1)}{(\Delta x)^2}$. Apply periodic boundary conditions.
4.  **Full Laplacian**: For each variable and time slice, compute the full Laplacian: $\nabla^2 \phi = \frac{\partial^2 \phi}{\partial x^2} + \frac{\partial^2 \phi}{\partial y^2} + \frac{\partial^2 \phi}{\partial z^2}$.
5.  **Divergence of Velocity**: For each time slice, compute the divergence of the velocity field: $\nabla \cdot \mathbf{v} = \frac{\partial v_x}{\partial x} + \frac{\partial v_y}{\partial y} + \frac{\partial v_z}{\partial z}$.
6.  **Curl of Velocity**: For each time slice, compute the components of the curl of the velocity field:
    *   $(\nabla \times \mathbf{v})_x = \frac{\partial v_z}{\partial y} - \frac{\partial v_y}{\partial z}$
    *   $(\nabla \times \mathbf{v})_y = \frac{\partial v_x}{\partial z} - \frac{\partial v_z}{\partial x}$
    *   $(\nabla \times \mathbf{v})_z = \frac{\partial v_y}{\partial x} - \frac{\partial v_x}{\partial y}$
7.  **Storage**: Store all these calculated derivatives, maintaining their original spatial and temporal dimensions.
8.  **Plotting**: For a chosen time slice (e.g., t=5) and a specific 2D plane (e.g., x-y at z=L/2), plot the spatial distribution of one of the calculated derivatives, for instance, $\frac{\partial \rho}{\partial x}$. This helps visually confirm the derivative calculations.

### Step 4: Calculation of Temporal Derivatives

Next, we need to compute how each variable changes over time.

1.  **Define Time Step**: The data has 10 time slices. Assume these are uniformly spaced. Since no total time duration is given, assume `Delta t = 1` (in arbitrary time units) between consecutive slices.
2.  **Temporal Derivatives**: For each variable (`density`, `velocity_x`, `velocity_y`, `velocity_z`) and for each spatial point (x, y, z):
    *   Calculate the temporal derivative using a central difference scheme across time slices. For a field $\phi$ and time step $\Delta t$, $\frac{\partial \phi}{\partial t}(t) \approx \frac{\phi(t+\Delta t) - \phi(t-\Delta t)}{2\Delta t}$. This means we will compute derivatives for time slices $t_1, \dots, t_{N-2}$ (i.e., from the second to the second-to-last time slice).
3.  **Storage**: Store these temporal derivatives, ensuring they align with the spatial dimensions and the valid time slices.
4.  **Plotting**: Select a specific spatial point (e.g., the center of the box, `(64, 64, 64)`). For this point, plot the original time series of `density` and its calculated temporal derivative ($\frac{\partial \rho}{\partial t}$) against time. This will show the temporal evolution and its rate of change at a specific location.

### Step 5: Construction of the Feature Library and Data Preparation

This is a critical step where we build the "ingredients" for our potential equations and prepare the data for regression.

1.  **Sample Preparation**: Flatten all spatial dimensions (128x128x128) and the valid time slices (t=1 to t=8, inclusive, due to central differencing) into a single "sample" dimension. Each sample will correspond to a unique (x, y, z, t) point where all derivatives are defined.
2.  **Feature Generation**: For each sample, construct the following candidate features. These will be the columns of our feature matrix:
    *   **Original Variables**: $\rho, v_x, v_y, v_z$.
    *   **Products of Variables**: $\rho^2, v_x^2, v_y^2, v_z^2, \rho v_x, \rho v_y, \rho v_z, v_x v_y, v_x v_z, v_y v_z$.
    *   **First Spatial Derivatives**: $\frac{\partial \rho}{\partial x}, \frac{\partial \rho}{\partial y}, \frac{\partial \rho}{\partial z}$, and similarly for $v_x, v_y, v_z$.
    *   **Full Convective Terms**:
        *   $\mathbf{v} \cdot \nabla \rho = v_x \frac{\partial \rho}{\partial x} + v_y \frac{\partial \rho}{\partial y} + v_z \frac{\partial \rho}{\partial z}$
        *   $(\mathbf{v} \cdot \nabla) v_x = v_x \frac{\partial v_x}{\partial x} + v_y \frac{\partial v_x}{\partial y} + v_z \frac{\partial v_x}{\partial z}$
        *   $(\mathbf{v} \cdot \nabla) v_y = v_x \frac{\partial v_y}{\partial x} + v_y \frac{\partial v_y}{\partial y} + v_z \frac{\partial v_y}{\partial z}$
        *   $(\mathbf{v} \cdot \nabla) v_z = v_x \frac{\partial v_z}{\partial x} + v_y \frac{\partial v_z}{\partial y} + v_z \frac{\partial v_z}{\partial z}$
    *   **Second Spatial Derivatives (Laplacians)**: $\nabla^2 \rho, \nabla^2 v_x, \nabla^2 v_y, \nabla^2 v_z$.
    *   **Density-Weighted Laplacians**: $\rho \nabla^2 \rho, \rho \nabla^2 v_x, \rho \nabla^2 v_y, \rho \nabla^2 v_z$.
    *   **Divergence of Velocity**: $\nabla \cdot \mathbf{v}$.
    *   **Density-Weighted Divergence**: $\rho (\nabla \cdot \mathbf{v})$.
    *   **Curl of Velocity Components**: $(\nabla \times \mathbf{v})_x, (\nabla \times \mathbf{v})_y, (\nabla \times \mathbf{v})_z$.
3.  **Feature Matrix Construction**: Organize these features into a 2D matrix, where each row is a sample and each column is a candidate feature.
4.  **Feature Scaling**: Standardize all features in the matrix (e.g., scale them to have zero mean and unit variance). This prevents features with larger magnitudes from dominating the regularization process.
5.  **Train/Test Split**: Split the scaled feature matrix and the corresponding target temporal derivatives (flattened) into training and testing sets (e.g., 80% training, 20% testing). This is crucial for assessing the generalization capability of the model.

### Step 6: Sparse Regression for Equation Discovery

Now we will use sparse regression to identify which terms from our feature library are most important for describing the temporal evolution of each variable.

1.  **Target Variables**: For each of the four target temporal derivatives ($\frac{\partial \rho}{\partial t}$, $\frac{\partial v_x}{\partial t}$, $\frac{\partial v_y}{\partial t}$, $\frac{\partial v_z}{\partial t}$), which are also flattened and split into training/testing sets:
    *   **Optimal Regularization Parameter Selection**: Use k-fold cross-validation (e.g., `LassoCV`) on the *training data* to automatically select the optimal regularization parameter (`alpha`) that minimizes the mean squared error on the validation folds. This ensures a robust and objective model selection.
    *   **Sparse Regression**: Perform LASSO regression using the selected `alpha` on the *training data* to identify the sparsest set of non-zero coefficients.
2.  **Equation Identification**: For each target variable, record the identified non-zero coefficients and their corresponding features. These will form our candidate governing equations.

### Step 7: Equation Validation and Performance Evaluation

After identifying candidate equations, we need to assess their accuracy and robustness on both seen and unseen data.

1.  **Prediction**: For each discovered equation, use the identified coefficients and the corresponding features from the *training set* and the *unseen test set* to predict the temporal derivative for all samples.
2.  **Quantitative Metrics**:
    *   Calculate the Mean Squared Error (MSE) between the predicted temporal derivatives and the actual temporal derivatives for *both the training set and the test set*.
    *   Calculate the R-squared score to quantify the proportion of variance in the actual temporal derivatives that is predictable from the discovered equation, for *both the training set and the test set*.
3.  **Plotting - Temporal Fit**: Select a few representative spatial points (e.g., the center of the box, a corner, and a random point). For each of these points, plot the actual temporal derivative against the predicted temporal derivative over time. This will visually assess how well the discovered equation captures the temporal dynamics at specific locations.
4.  **Plotting - Global Fit**: Create scatter plots where the x-axis is the actual temporal derivative and the y-axis is the predicted temporal derivative for *all samples in both the training set and the test set*. This provides a global view of the model's performance and helps identify any systematic biases.
5.  **Plotting - Residual Analysis**:
    *   Generate scatter plots of the residuals (actual temporal derivative - predicted temporal derivative) against the predicted values for each variable, for *both the training set and the test set*.
    *   Generate histograms of these residuals for *both the training set and the test set*. This helps identify systematic biases, non-linearities, or heteroscedasticity.

### Step 8: Interpretation and Visualization of Term Contributions

Finally, we will interpret the discovered equations and visualize the contributions of their individual terms.

1.  **Equation Presentation**: Clearly present the identified equations for $\frac{\partial \rho}{\partial t}$, $\frac{\partial v_x}{\partial t}$, $\frac{\partial v_y}{\partial t}$, and $\frac{\partial v_z}{\partial t}$, including their coefficients.
2.  **Plotting - Spatial Fit**: For a chosen time slice (e.g., t=5) and a 2D plane (e.g., x-y at z=L/2), visualize the spatial distribution of the actual temporal derivative and the spatial distribution of the predicted temporal derivative for each variable. This helps to see where the model performs well or poorly spatially.
3.  **Plotting - Term Contributions**: For the same chosen time slice and 2D plane, for each discovered equation, plot the spatial distribution of the individual terms that constitute the equation. For example, if $\frac{\partial \rho}{\partial t} = A \cdot \rho + B \cdot \nabla^2 \rho$, plot $A \cdot \rho$ and $B \cdot \nabla^2 \rho$ separately. This will help us understand which physical processes (represented by the terms) dominate in different regions of the system.