# transmission
Moving things in 3D using OMPL. I admit it is super buggy and unorganized.

## How to Run
First, you'll need uv to run this project easily.

### `main.py`
this plans the path using OMPL, it is not tightly integrated with generating visuals yet, but that will be done soon for ease of running it. It will return a path that is printed to the terminal.

### `visualize.py`
This is for GIF/animation generation. Recommended to run this headless. You can use it by adding a `nd.array` that represents the poses that the object takes.

### `plots.py`
Just generating plots for the report. Nothing special in particular

## Gifs!
Here are some of the gifs I generated for this assignment.

The GIF that fooled me into thinking I was done with this homework:
![moving using RRT planning algo](transmission_path_rrt_star.gif)


What an actual "full run" ended up looking like:
![moving using RRT planning algo](transmission_path_test.gif)

## To-Do list (clean up only)
A short to-do list for myself to clean this up to make it more readable (logic remains unchanged from submission date)
- [ ] docstrings
- [ ] explanation of OMPL setup
- [ ] 