import numpy as np
import matplotlib.pyplot as plt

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
    
    def plot_cylinders(self, path, trajectory=None):
        """Display the spatial route and an equal-scale projection together."""
        from matplotlib.patches import Circle
        fig = plt.figure(figsize=(11, 5.1), layout="constrained")
        ax = fig.add_subplot(121, projection="3d", computed_zorder=False)
        top = fig.add_subplot(122, aspect="equal")
        theta = np.linspace(0, 2*np.pi, 32)
        for x, y, h, r in self.cylinders:
            xx, yy = x+r*np.cos(theta), y+r*np.sin(theta)
            ax.plot_surface(*np.broadcast_arrays(xx, yy, np.array([[0], [h]])),
                            color="#80aaca", alpha=.38, linewidth=0)
            top.add_patch(Circle((x, y), r+.2, fc="#dce9f2", ec="#91acc2", lw=.6))
            top.add_patch(Circle((x, y), r, fc="#537999"))
        ax.set(xlim=(0,20), ylim=(0,20), zlim=(0,5), xlabel="x (m)",
               ylabel="y (m)", zlabel="z (m)", title="3D flight path")
        ax.set_box_aspect(self.space_size)
        ax.view_init(29, -62)
        top.set(xlim=(0,20), ylim=(0,20), xlabel="x (m)", ylabel="y (m)",
                title="Top view  /  0.20 m safety margin")
        top.grid(alpha=.18)
        top.set_axisbelow(True)
        for panel, dim in [(ax,3), (top,2)]:
            panel.plot(*path[:, :dim].T, color="#be4828", lw=2, zorder=5,
                       marker="o", ms=4, label="Path")
            if trajectory is not None:
                panel.plot(*trajectory[:, :dim].T, color="#172e4b", lw=1.3,
                           ls="--", zorder=6, label="Trajectory")
            for pt, name, color, marker in [(path[0],"Start","#008473","o"),
                                             (path[-1],"Goal","#af3620","*")]:
                panel.scatter(*pt[:dim], s=85, color=color, marker=marker,
                              zorder=7, label=name)
        top.legend(loc="upper left", fontsize=8)
        return fig
