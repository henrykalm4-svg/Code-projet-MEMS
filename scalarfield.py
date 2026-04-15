import numpy as np
from scipy.ndimage import binary_dilation


class ScalarField:
    """
    Grille scalaire pour résoudre l'équation de Laplace par relaxation.
    Supporte les grilles 2D et 3D.
    """

    def __init__(self, shape):
        """
        Paramètres
        ----------
        shape : tuple - (Nx, Ny) en 2D ou (Nx, Ny, Nz) en 3D
        """
        self.shape = shape
        self.values = np.zeros(shape)          # potentiel V partout = 0 au départ
        self.boundary_mask = np.zeros(shape, dtype=bool)  # True là où on fixe V
        self._conditions = []                  # liste des conditions aux limites

    def add_boundary_condition(self, region, value):
        """
        Ajoute une condition aux limites : fixe V=value sur la région donnée.

        Paramètres
        ----------
        region : tuple de slices - ex: (slice(0,3), slice(None))
        value  : float - tension à appliquer
        """
        self._conditions.append((region, value))

    def apply_conditions(self):
        """
        Applique toutes les conditions aux limites sur la grille.
        Met aussi à jour le masque boundary_mask.
        """
        for region, value in self._conditions:
            self.values[region] = value
            self.boundary_mask[region] = True

    def solve_laplace_by_relaxation(self, tol=1e-5, max_iter=10000):
        """
        Résout ∇²V = 0 par la méthode de relaxation de Gauss-Seidel.
        Chaque point intérieur devient la moyenne de ses voisins.
        Les points du boundary_mask restent fixes.
        """
        dim = len(self.shape)

        for iteration in range(max_iter):
            V_old = self.values.copy()

            if dim == 2:
                # Moyenne des 4 voisins (haut, bas, gauche, droite)
                self.values[1:-1, 1:-1] = 0.25 * (
                    self.values[2:,   1:-1] +   # voisin +x
                    self.values[:-2,  1:-1] +   # voisin -x
                    self.values[1:-1, 2:  ] +   # voisin +y
                    self.values[1:-1, :-2 ]     # voisin -y
                )

            elif dim == 3:
                # Moyenne des 6 voisins (x, y, z)
                self.values[1:-1, 1:-1, 1:-1] = (1/6) * (
                    self.values[2:,   1:-1, 1:-1] +
                    self.values[:-2,  1:-1, 1:-1] +
                    self.values[1:-1, 2:,   1:-1] +
                    self.values[1:-1, :-2,  1:-1] +
                    self.values[1:-1, 1:-1, 2:]   +
                    self.values[1:-1, 1:-1, :-2]
                )

            # Réappliquer les conditions aux limites (elles ne bougent jamais)
            for region, value in self._conditions:
                self.values[region] = value

            # Critère de convergence : variation maximale entre deux itérations
            diff = np.max(np.abs(self.values - V_old))
            if diff < tol:
                print(f"  Convergé en {iteration + 1} itérations (diff={diff:.2e})")
                return

        print(f"  Attention : pas convergé après {max_iter} itérations (diff={diff:.2e})")

    def gradient(self):
        """
        Calcule le gradient de V par différences finies centrées.

        Retourne
        --------
        En 2D : (dV/dx, dV/dy)
        En 3D : (dV/dx, dV/dy, dV/dz)
        """
        grads = np.gradient(self.values)
        return grads  # liste de tableaux, un par dimension

    def boundary_outline(self, mask=None):
        """
        Calcule le contour extérieur d'un masque (les pixels juste à l'extérieur).
        Utilisé pour intégrer le champ E·n et calculer la charge Q.

        Paramètres
        ----------
        mask : array bool ou None - si None, utilise self.boundary_mask

        Retourne
        --------
        En 2D : (outline, nx, ny)   - masque du contour + normales unitaires
        En 3D : (outline, nx, ny, nz)
        """
        if mask is None:
            mask = self.boundary_mask

        # Dilatation : pixels adjacents au masque
        dilated = binary_dilation(mask)

        # Contour = dilaté MINUS le masque lui-même
        outline = dilated & ~mask

        # Normales = gradient du masque (pointe vers l'extérieur)
        grads = np.gradient(mask.astype(float))

        if len(self.shape) == 2:
            gx, gy = grads
            norm = np.sqrt(gx**2 + gy**2)
            norm[norm == 0] = 1  # éviter division par zéro
            # Négatif : gradient pointe vers l'intérieur, on veut vers l'extérieur
            return outline, -gx / norm, -gy / norm

        elif len(self.shape) == 3:
            gx, gy, gz = grads
            norm = np.sqrt(gx**2 + gy**2 + gz**2)
            norm[norm == 0] = 1
            return outline, -gx / norm, -gy / norm, -gz / norm