import math
import os
import numpy as np
import matplotlib.pyplot as plt

data = [
    [1, 1413, 22, 694, 43, 806, 64, 817, 85, 898],
    [2, 828, 23, 764, 44, 713, 65, 715, 86, 909],
    [3, 1235, 24, 679, 45, 1145, 66, 629, 87, 997],
    [4, 961, 25, 651, 46, 1103, 67, 569, 88, 707],
    [5, 769, 26, 865, 47, 699, 68, 493, 89, 984],
    [6, 578, 27, 672, 48, 1031, 69, 589, 90, 722],
    [7, 732, 28, 691, 49, 678, 70, 572, 91, 708],
    [8, 951, 29, 832, 50, 582, 71, 686, 92, 627],
    [9, 937, 30, 820, 51, 842, 72, 515, 93, 673],
    [10, 989, 31, 835, 52, 704, 73, 704, 94, 548],
    [11, 821, 32, 998, 53, 608, 74, 610, 95, 738],
    [12, 917, 33, 724, 54, 736, 75, 532, 96, 713],
    [13, 924, 34, 709, 55, 733, 76, 971, 97, 618],
    [14, 1318, 35, 679, 56, 634, 77, 845, 98, 647],
    [15, 727, 36, 840, 57, 725, 78, 659, 99, 846],
    [16, 609, 37, 564, 58, 626, 79, 636, 100, 698],
    [17, 1178, 38, 780, 59, 633, 80, 786, 101, 494],
    [18, 582, 39, 627, 60, 734, 81, 884, 102, 1078],
    [19, 812, 40, 631, 61, 662, 82, 1065, 103, 431],
    [20, 1241, 41, 602, 62, 708, 83, 630, 104, 903],
    [21, 512, 42, 461, 63, 643, 84, 641, 105, 1128],
]

mapping = {}

for row in data:
    for i in range(0, len(row), 2):
        index = row[i]
        value = row[i+1]
        mapping[index] = value

values = [mapping[i] for i in sorted(mapping.keys())]

cell_sizes = [50, 75, 100, 125, 150]

cell_count_by_size = {size: [] for size in cell_sizes}

for step in range(2, 7):
    size_idx = step - 2
    for i in range(len(values)):
        window = values[i:i+step]
        cell_count_by_size[cell_sizes[size_idx]].append((max(window) - min(window)) / cell_sizes[size_idx])

cell_count = dict.fromkeys(cell_sizes, 0)

for step in range(2, 7):
    size_idx = step - 2
    for i in range(0, len(cell_count_by_size[cell_sizes[size_idx]]), step):
        cell_count[cell_sizes[size_idx]] += cell_count_by_size[cell_sizes[size_idx]][i]

n = len(cell_count)

x_mean = sum(math.log(v) for v in cell_count) / n
y_mean = sum(math.log(cell_count[v]) for v in cell_count) / n

sum_xy = 0
sum_xpow = 0

num = den = 0.0
for v in cell_count:
    x = math.log(v) - x_mean
    y = math.log(cell_count[v]) - y_mean
    num += x * y
    den += x * x

b = num / den
a = y_mean - b * x_mean

ss_res = 0
for v in cell_count:
    actual_y = math.log(cell_count[v])
    predicted_y = a + b * math.log(v)
    ss_res += (actual_y - predicted_y) ** 2

ss_tat = 0
for v in cell_count:
    actual_y = math.log(cell_count[v])
    ss_tat += (actual_y - y_mean) ** 2

r_2 = 1 - ss_res / ss_tat

hurst = 2+b

xs = np.log(np.array(sorted(cell_count.keys()), dtype=float))
ys = np.log(np.array([cell_count[s] for s in sorted(cell_count.keys())], dtype=float))

x_line = np.linspace(xs.min(), xs.max())
y_line = a + b*x_line

plt.figure(figsize=(8, 6))
plt.scatter(
    xs, ys,
    color='red',
    edgecolor='black',
    linewidths=1,
    s=50,
    alpha=0.85
)
plt.plot(xs, ys, color='red', linestyle='-', linewidth=2)
plt.plot(x_line, y_line, label="Лінія МНК", color='black')
plt.xlabel("Логарифм розміру клітинок")
plt.ylabel("Логарифм к-сті клітинок")
plt.title("Визначення фрактальної розмірності")
plt.grid(True, which="both")
plt.legend()
plt.show()

avg = sum(values) / len(values)

deviations = [v - avg for v in values]

cumulative_sum = []
running = 0.0
for d in deviations:
    running += d
    cumulative_sum.append(running)

print(cumulative_sum)

r_n = max(cumulative_sum) - min(cumulative_sum)

s_n = math.sqrt(sum((v - avg)**2 for v in values) / len(values))

c_n = r_n / (s_n * (len(values) ** hurst))

print("Коефіцієнти регресії:")
print(f"a = {a:.6f}, b = {b:.6f}, R^2 = {r_2:.6f}, H = {hurst:.2f}, C_n = {c_n:.2f}")

plt.plot(values[:-1], values[1:], '-o', markersize=3)
plt.show()

def distance(p1, p2):
    return np.linalg.norm(p1 - p2)

def is_quasicycle(points):
    if len(points) < 4:
        return False
    
    # (A) кути між послідовними векторами
    v = np.diff(points, axis=0)
    cross_signs = np.sign(np.cross(v[:-1], v[1:]))
    # усі кути мають однаковий знак → випукла фігура
    if np.all(cross_signs > 0) or np.all(cross_signs < 0):
        # (B) відстані
        d_start_end = distance(points[0], points[-1])
        d_first = distance(points[0], points[1])
        d_last = distance(points[-2], points[-1])
        if d_start_end < d_first and d_start_end < d_last:
            return True
    return False

x = np.array(values)
points = np.column_stack((x[:-1], x[1:]))

quasicycles = []
for start in range(len(points) - 4):
    for end in range(start + 4, len(values)):
        segment = points[start:end]
        if is_quasicycle(segment):
            quasicycles.append((start, end))

centers_t = []

for i, (start, end) in enumerate(quasicycles, start=0):
    # segment = points[start:end]

    # x_max, x_min = max(segment[:,0]), min(segment[:,0])
    # y_max, y_min = max(segment[:,1]), min(segment[:,1])

    # c_x = (x_min + x_max) / 2.0
    # c_y = (y_min + y_max) / 2.0

    t_center = (start + end) // 2
    centers_t.append(t_center)

centers_t = np.array(centers_t)

centers_values = np.array([values[t] for t in centers_t])

plt.figure(figsize=(10,4))
plt.plot(values, '-o', markersize=3, label='time series')
plt.scatter(centers_t, centers_values, c='red', s=60, label='quasicycle centers')
plt.xlabel("t (index)")
plt.ylabel("x(t)")
plt.title("Time series with quasicycle centers")
plt.legend()
plt.grid(True)
plt.show()

recurrent_matrix = np.zeros((len(values)-1, len(values)-1))

points = np.column_stack((values[:-1], values[1:]))
eta = 70

for x, px in enumerate(points):
    for y, py in enumerate(points):
        rec_v = 0 if math.dist(px, py) > eta else 1
        recurrent_matrix[x][y] = rec_v

plt.imshow(recurrent_matrix, cmap='binary', origin='lower')
plt.title("Recurrence Plot")
plt.xlabel("Time index")
plt.ylabel("Time index")
plt.colorbar(label='Recurrence')
plt.show()
