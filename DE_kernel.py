import time
from aiohappyeyeballs import pop_addr_infos_interleave
from numba import cuda, float32, int64
from numba.cuda.random import create_xoroshiro128p_states, xoroshiro128p_uniform_float32
import math
import numpy as np
from metadata import METADATA


@cuda.jit
def init_populations(populations, N_actuator, states):
    pop_idx = cuda.grid(1)

    for i in range(populations.shape[0]):
        for j in range(N_actuator * 2):
            if j < N_actuator:
                # el in [0,1]
                populations[i][j] = xoroshiro128p_uniform_float32(states, pop_idx)

            else:
                # ua in [-0.15, 0.15]
                populations[i][j] = (2 * xoroshiro128p_uniform_float32(states, pop_idx) - 1) * 0.15



@cuda.jit(device=True)
def generate_external_disturbance_kernel(t, omega, max_omega, d, constant=False):
    """GPU implementation of disturbance generation"""
    if constant:
        for i in range(3):
            d[i] = 0.0
    else:
        omega_x = omega[0] * max_omega
        omega_y = omega[1] * max_omega
        omega_z = omega[2] * max_omega

        # X component: 3cos(10ωt) + 4sin(3ωt) - 10
        d[0] = (3.0 * math.cos(10.0 * omega_x * t) +
                4.0 * math.sin(3.0 * omega_x * t) - 10.0)

        # Y component: 1.5sin(2ωt) + cos(5ωt) + 15
        d[1] = (1.5 * math.sin(2.0 * omega_y * t) +
                math.cos(5.0 * omega_y * t) + 15.0)

        # Z component: 3sin(10ωt) + 8sin(4ωt) + 10
        d[2] = (3.0 * math.sin(10.0 * omega_z * t) +
                8.0 * math.sin(4.0 * omega_z * t) + 10.0)

        # Scale by 1e-5
        for i in range(3):
            # d[i] *= 1e-5
            d[i] *= 0


@cuda.jit(device=True)
def get_weight_kernel(el_para, weight, N_actuator):
    """Device function for weight matrix calculation"""
    for i in range(N_actuator):
        for j in range(N_actuator):
            weight[i, j] = 1.0 - el_para[i] if i == j else 0.0


@cuda.jit
def DE_kernel(
        populations,  # Current population [pop_size, param_dim]
        u_c,  # Control inputs [time_steps, N_actuator]
        part_left,  # Residual part [time_steps, 3]
        part_left_RW,  # Residual part of RW [time_steps, N_actuator]
        config_matrix,  # Configuration matrix [3, N_actuator]
        F, CR,  # Algorithm parameters
        eloss_range,  # Loss parameter range [min, max]
        bias_range,  # Bias parameter range [min, max]
        time_steps,  # Total time steps
        dt,  # Time step size
        max_omega,  # Maximum disturbance frequency
        best_solution,  # Current best solution [param_dim]
        best_fitness,  # Current best fitness
        new_populations,  # Output new population
        new_fitness,  # Output new fitness
        constant_disturbance,  # Whether to use constant disturbance,
        states,
):
    pop_idx = cuda.grid(1)
    if pop_idx >= populations.shape[0]:
        return

    # local memory for intermediate calculations
    N_actuator = 4
    shared_weights = cuda.local.array(shape=(N_actuator, N_actuator), dtype=float32)
    shared_u_actual = cuda.local.array(shape=N_actuator, dtype=float32)
    shared_tau = cuda.local.array(shape=3, dtype=float32)
    shared_d = cuda.local.array(shape=3, dtype=float32)
    shared_omega = cuda.local.array(shape=3, dtype=float32)

    # Mutation phase
    a = pop_idx
    b = pop_idx
    c = pop_idx
    while a == pop_idx:
        a = int(xoroshiro128p_uniform_float32(states, pop_idx) * (populations.shape[0] - 1))
    while b == pop_idx or b == a:
        b = int(xoroshiro128p_uniform_float32(states, pop_idx) * (populations.shape[0] - 1))
    while c == pop_idx or c == a or c == b:
        c = int(xoroshiro128p_uniform_float32(states, pop_idx) * (populations.shape[0] - 1))

    mutant = cuda.local.array(8, float32)
    for j in range(populations.shape[1]):
        mutant[j] = populations[a, j] + F * (populations[b, j] - populations[c, j])

    # Boundary constraints
    for j in range(N_actuator):
        mutant[j] = min(max(mutant[j], eloss_range[0]), eloss_range[1])
    for j in range(N_actuator, populations.shape[1]):
        mutant[j] = min(max(mutant[j], bias_range[0]), bias_range[1])

    # # Crossover phase
    trial = cuda.local.array(8, float32)
    j_rand = int(xoroshiro128p_uniform_float32(states, pop_idx) * (populations.shape[1] - 1))
    for j in range(populations.shape[1]):
        if xoroshiro128p_uniform_float32(states, pop_idx) < CR or j == j_rand:
            trial[j] = mutant[j]
        else:
            trial[j] = populations[pop_idx, j]

    # Fitness evaluation
    error = 0.0
    error_1 = 0.0
    error_2 = 0.0
    el_para = trial[:N_actuator]
    ua_para = trial[N_actuator:]

    for t in range(time_steps):
        # Calculate weight matrix
        get_weight_kernel(el_para, shared_weights, N_actuator)

        # Calculate actual control: u_actual = weight @ u_c[t] + ua_para
        for k in range(N_actuator):
            shared_u_actual[k] = ua_para[k]
            for l in range(N_actuator):
                shared_u_actual[k] += shared_weights[k, l] * u_c[t, l]

        # Calculate output: tau = config_matrix @ u_actual
        for m in range(3):
            shared_tau[m] = 0.0
            for n in range(N_actuator):
                shared_tau[m] += config_matrix[m, n] * shared_u_actual[n]

        # Generate disturbance
        for o in range(3):
            shared_omega[o] = 2 * xoroshiro128p_uniform_float32(states, pop_idx) - 1  # Random omega in [-1, 1]
        generate_external_disturbance_kernel(
            t * dt, shared_omega, max_omega, shared_d, constant_disturbance
        )

        # Calculate error (spacecraft dynamics error)
        diff_1 = 0.0
        for p in range(3):
            diff_1 += (part_left[t, p] - shared_tau[p] - shared_d[p]) ** 2
            # diff_1 += abs(part_left[t, p] - shared_tau[p] - shared_d[p])
        error_1 += math.sqrt(diff_1)
        # error_1 += diff_1

        # Calculate error (reaction wheel dynamics error)
        diff_2 = 0.0
        for p in range(N_actuator):
            diff_2 += abs(part_left_RW[t, p] - shared_u_actual[p])
        error_2 += diff_2

    # sum
    error = 0.1 * error_1 + 1 * error_2

    # Selection phase
    current_fitness = new_fitness[pop_idx]

    # fitness = - error
    if - error >= current_fitness:  # better solution
        for j in range(populations.shape[1]):
            new_populations[pop_idx, j] = trial[j]
        new_fitness[pop_idx] = -error

        # Atomically update global best
        if - error >= best_fitness[0] + 1e-3:  # Only update solution if we got new best
            for j in range(populations.shape[1]):
                best_solution[j] = trial[j]
            best_fitness[0] = - error

    else:  # worse solution
        for j in range(populations.shape[1]):
            new_populations[pop_idx, j] = populations[pop_idx, j]
        new_fitness[pop_idx] = current_fitness




def DE_GPU_optimized(u_c, part_left, part_left_RW, N_pop=200, max_iter=100, F=0.4, CR=0.8, constant_disturbance=False):
    """Optimized GPU DE implementation with accurate disturbance generation"""



    populations = np.zeros(shape=[N_pop, 8])

    # Prepare data
    pop_np = np.array(populations, dtype=np.float32)
    u_c_np = np.array(u_c, dtype=np.float32)
    part_left_np = np.array(part_left, dtype=np.float32)
    part_left_RW_np = np.array(part_left_RW, dtype=np.float32)
    config_matrix = np.array(METADATA['config_matrix'], dtype=np.float32)

    # Device memory allocation
    d_pop = cuda.to_device(pop_np)
    d_u_c = cuda.to_device(u_c_np)
    d_part_left = cuda.to_device(part_left_np)
    d_part_left_RW = cuda.to_device(part_left_RW_np)
    d_config = cuda.to_device(config_matrix)
    d_new_pop = cuda.device_array_like(d_pop)
    d_best = cuda.to_device(pop_np[0])
    d_best_fitness = cuda.to_device(np.array([-np.inf], dtype=np.float32))

    # Calculate parameters
    time_steps = int(METADATA['time_step_detection'] / METADATA['time_step_control'])
    param_dim = pop_np.shape[1]

    # Kernel configuration
    threads_per_block = 32
    # threads_per_block = 128
    blocks_per_grid = (pop_np.shape[0] + threads_per_block - 1) // threads_per_block
    rng_states = create_xoroshiro128p_states(threads_per_block * blocks_per_grid, seed=METADATA['seed'])

    # Initial fitness evaluation
    fitness = np.ones(pop_np.shape[0], dtype=np.float32) * - np.inf
    d_fitness = cuda.to_device(fitness)

    time_list = []
    start_t =  time.time()

    init_populations[blocks_per_grid, threads_per_block](d_pop, METADATA['N_actuator'], rng_states)

    end_t = time.time()
    consumed_time = end_t - start_t
    time_list.append(consumed_time)
    print('Inference Time: ', np.sum(time_list))

    DE_kernel[blocks_per_grid, threads_per_block](
        d_pop, d_u_c, d_part_left, d_part_left_RW, d_config, F, CR,
        np.array(METADATA['eloss_range'], dtype=np.float32),
        np.array(METADATA['bias_range'], dtype=np.float32),
        time_steps, METADATA['time_step_control'],
        METADATA['max_omega'],
        d_best, d_best_fitness, d_pop, d_fitness,
        constant_disturbance, rng_states
    )


    # Main optimization loop
    for iter in range(max_iter):
        DE_kernel[blocks_per_grid, threads_per_block](
            d_pop, d_u_c, d_part_left, d_part_left_RW, d_config, F, CR,
            np.array(METADATA['eloss_range'], dtype=np.float32),
            np.array(METADATA['bias_range'], dtype=np.float32),
            time_steps, METADATA['time_step_control'],
            METADATA['max_omega'],
            d_best, d_best_fitness, d_new_pop, d_fitness,
            constant_disturbance, rng_states
        )

        d_pop, d_new_pop = d_new_pop, d_new_pop


        # if iter % 10 == 0:
        #     current_best = d_best.copy_to_host()
        #     current_fitness = d_best_fitness.copy_to_host()[0]
        #     # print(repr(d_new_pop.copy_to_host()))
        #     # print(repr(d_fitness.copy_to_host()))
        #     # print(repr(d_best.copy_to_host()), d_best_fitness.copy_to_host())
        #     print("-" * 30)
        #     print(f"Iter {iter}: Best Fitness = {current_fitness:.6f}")


    # Get final results
    best_solution = d_best.copy_to_host()
    best_fitness = d_best_fitness.copy_to_host()[0]
    return best_solution, best_fitness
