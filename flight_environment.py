import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

class FlightEnvironment:
    def __init__(self,obs_num):
        self.env_width = 20.0
        self.env_length = 20.0
        self.env_height = 5
        self.space_size = (self.env_width,self.env_length,self.env_height)
        self._obs_num = obs_num

        self.cylinders = self.generate_random_cylinders(self.space_size,self._obs_num,0.1,0.3,5,5)




    def generate_random_cylinders(self,space_size, N,
                              min_radius, max_radius,
                              min_height, max_height,
                              max_tries=100000):

        X, Y, Z = space_size
        cylinders = []
        tries = 0

        while len(cylinders) < N and tries < max_tries:
            tries += 1

            r = np.random.uniform(min_radius, max_radius)
            h = np.random.uniform(min_height, min(max_height, Z))

            x = np.random.uniform(r, X - r)
            y = np.random.uniform(r, Y - r)

            candidate = np.array([x, y, h, r])

            no_overlapping = True
            for c in cylinders:
                dx = x - c[0]
                dy = y - c[1]
                dist = np.hypot(dx, dy)
                if dist < (r + c[3]):  
                    no_overlapping = False
                    break

            if no_overlapping:
                cylinders.append(candidate)

        if len(cylinders) < N:
            raise RuntimeError("Unable to generate a sufficient number of non-overlapping cylinders with the given parameters. Please reduce N or decrease the radius range.")

        return np.vstack(cylinders)
    

    def is_outside(self,point):
        """
        Check whether a 3D point lies outside the environment boundary.

        Parameters:
            point : tuple or list (x, y, z)
                The coordinates of the point to be checked.

        Returns:
            bool
                True  -> the point is outside the environment limits  
                False -> the point is within the valid environment region
        """

        x,y,z = point
        if (0 <= x <= self.env_width and
                0 <= y <= self.env_length and
                0 <= z <= self.env_height):
            outside_env = False
        else:
            outside_env = True
        return outside_env
    


    def is_collide(self, point, epsilon=0.2):
            """
            Check whether a point in 3D space collides with a given set of cylinders (including a safety margin).

            Parameters:
                point: A numpy array or tuple of (x, y, z)
                cylinders: An N×4 numpy array, each row is [cx, cy, h, r]
                        where cx, cy are the cylinder center coordinates in XY,
                        h is the height, and r is the radius
                epsilon: Safety margin; if the point is closer than (r + epsilon),
                        it is also considered a collision

            Returns:
                True  -> Collision (or too close)
                False -> Safe
            """
            cylinders = self.cylinders
            px, py, pz = point

            for cx, cy, h, r in cylinders:
                if not (0 <= pz <= h):
                    continue 
                dist_xy = np.sqrt((px - cx)**2 + (py - cy)**2)
                if dist_xy <= (r + epsilon):
                    return True   
            
            return False
    
    def plot_cylinders(self, path=None, trajectory=None):
        """左：三维视图；右：俯视图，浅色圆环是 0.2 m 安全区。"""
        fig = plt.figure(figsize=(12.5, 5.6), layout="constrained")
        fig.get_layout_engine().set(wspace=.06)
        grid = fig.add_gridspec(1, 2, width_ratios=(1.32, 1))
        ax = fig.add_subplot(grid[0], projection="3d", computed_zorder=False)
        top = fig.add_subplot(grid[1], aspect="equal")
        theta = np.linspace(0, 2*np.pi, 25)

        # 由远及近画圆柱，遮挡关系才正确
        ax.view_init(elev=32, azim=-62)
        eye = np.array([np.cos(np.radians(-62)), np.sin(np.radians(-62))])
        for x, y, h, r in self.cylinders[np.argsort(self.cylinders[:, :2] @ eye)]:
            xx, yy = x+r*np.cos(theta), y+r*np.sin(theta)
            ax.plot_surface(*np.broadcast_arrays(xx, yy, np.array([[0], [h]])),
                            color="#9DB4C8", alpha=.45, linewidth=0)
            ax.plot(xx, yy, h, color="#5F7F9C", lw=.6)
            top.add_patch(Circle((x, y), r+.2, fc="#E6EDF3", ec="#B4C5D4", lw=.5))
            top.add_patch(Circle((x, y), r, fc="#6C8BA7", lw=0))

        if path is not None:
            path = np.asarray(path, float)
            line = path if trajectory is None else np.asarray(trajectory)
            ax.plot(line[:, 0], line[:, 1], 0, color="#444444", alpha=.35, lw=1.2, ls=":")
            for panel, dim in ((ax, 3), (top, 2)):
                panel.plot(*line[:, :dim].T, color="#D1495B", lw=2.2, zorder=5,
                           label="Path" if trajectory is None else "Trajectory")
                panel.scatter(*path[1:-1, :dim].T, s=22, fc="white", ec="#D1495B",
                              lw=1.3, zorder=6, label="Waypoints")
                for pt, name, color, mark in ((path[0], "Start", "#2A7F62", "o"),
                                              (path[-1], "Goal", "#E09F3E", "*")):
                    panel.scatter(*pt[:dim], s=70 if mark == "o" else 170, color=color,
                                  marker=mark, edgecolors="white", lw=.8, zorder=7, label=name)
            top.legend(loc="lower right", fontsize=9, framealpha=.95)

        ax.set(xlim=(0, self.env_width), ylim=(0, self.env_length), zlim=(0, self.env_height),
               xlabel="x (m)", ylabel="y (m)", zlabel="z (m)", zticks=(0, 2.5, 5))
        ax.set_box_aspect((self.env_width, self.env_length, 1.6*self.env_height), zoom=1.12)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((.97, .975, .98, 1))
            axis._axinfo["grid"].update(color="#DDE3E8", linewidth=.6)
        top.set(xlim=(0, self.env_width), ylim=(0, self.env_length),
                xlabel="x (m)", ylabel="y (m)")
        top.spines[["top", "right"]].set_visible(False)
        return fig
