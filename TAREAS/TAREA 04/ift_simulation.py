import heapq
import numpy as np
import matplotlib.pyplot as plt

def run_toy_example():
    """
    Ejemplo didáctico paso a paso en una matriz de 3x3
    Ideal para transcribir y explicar a mano.
    """
    print("=" * 60)
    print("EJEMPLO DIDÁCTICO PASO A PASO DE IFT EN MATRIZ 3x3")
    print("=" * 60)
    
    # Imagen de intensidad 3x3
    # Objeto brillante en la esquina sup-izq (intensidad ~ 90-100)
    # Fondo oscuro en la esquina inf-der (intensidad ~ 10-20)
    I = np.array([
        [90, 85, 40],
        [80, 50, 20],
        [30, 20, 10]
    ], dtype=int)
    
    H, W = I.shape
    print("\n1. Imagen Original I (3x3):")
    print(I)
    
    # Semillas:
    # Semilla 1 (Objeto): (0, 0), Etiqueta 1
    # Semilla 2 (Fondo): (2, 2), Etiqueta 2
    seeds = [
        ((0, 0), 1), # p0 = (0,0), Objeto
        ((2, 2), 2)  # p8 = (2,2), Fondo
    ]
    
    print("\nSemillas iniciales:")
    print(" - Semilla 1 (Objeto, Label=1): nodo (0, 0) con valor 90")
    print(" - Semilla 2 (Fondo, Label=2): nodo (2, 2) con valor 10")
    
    # Usaremos 4-vecinos
    # Costo de camino f_max: f(pi . <p, q>) = max(C(p), w(p, q))
    # donde w(p, q) = |I(p) - I(q)| (gradiente local / diferencia de intensidad)
    
    C = np.full((H, W), np.inf)
    L = np.zeros((H, W), dtype=int)
    P = np.full((H, W), None) # Predecesor
    
    # Cola de prioridad Q: elementos (costo, (r, c))
    Q = []
    
    # Inicialización
    for (r, c), label in seeds:
        C[r, c] = 0
        L[r, c] = label
        P[r, c] = (r, c) # o nil/self
        heapq.heappush(Q, (0, (r, c)))
        
    print("\nInicialización:")
    print("Matriz de Costos C inicial:\n", C)
    print("Matriz de Etiquetas L inicial:\n", L)
    
    step = 1
    while Q:
        cost_p, (pr, pc) = heapq.heappop(Q)
        
        # Si ya se procesó con un costo menor, continuar
        if cost_p > C[pr, pc]:
            continue
            
        print(f"\n--- PASO {step}: Extraer nodo ({pr}, {pc}) con Costo C = {cost_p}, Etiqueta L = {L[pr, pc]} ---")
        
        # 4-vecinos
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = pr + dr, pc + dc
            if 0 <= nr < H and 0 <= nc < W:
                neighbors.append((nr, nc))
                
        for (nr, nc) in neighbors:
            # Peso de la arista w(p, q) = |I(p) - I(q)|
            w_pq = abs(I[pr, pc] - I[nr, nc])
            # Función de costo f_max (tipo watershed / minimax path)
            cand_cost = max(C[pr, pc], w_pq)
            
            print(f"  Examinando vecino ({nr}, {nc}) [I={I[nr, nc]}]: w(( {pr},{pc} ) -> ( {nr},{nc} )) = |{I[pr, pc]} - {I[nr, nc]}| = {w_pq}")
            print(f"    Costo candidato = max(C({pr},{pc}), {w_pq}) = max({C[pr, pc]}, {w_pq}) = {cand_cost}")
            
            if cand_cost < C[nr, nc]:
                print(f"    -> MEJORA encontrada! C({nr},{nc}) pasa de {C[nr, nc]} a {cand_cost}. L({nr},{nc}) = {L[pr, pc]}")
                C[nr, nc] = cand_cost
                L[nr, nc] = L[pr, pc]
                P[nr, nc] = (pr, pc)
                heapq.heappush(Q, (cand_cost, (nr, nc)))
            else:
                print(f"    -> No mejora (Costo actual C({nr},{nc}) = {C[nr, nc]} <= {cand_cost})")
                
        step += 1
        
    print("\n" + "=" * 60)
    print("RESULTADOS FINALES DEL IFT:")
    print("=" * 60)
    print("\nMatriz Final de Costos C:")
    print(C)
    print("\nMatriz Final de Segmentación L (1 = Objeto, 2 = Fondo):")
    print(L)
    print("\nMatriz de Predecesores P:")
    for r in range(H):
        row_str = " | ".join([f"{P[r, c]}" for c in range(W)])
        print(f"Fila {r}: {row_str}")

def run_visual_segmentation():
    """
    Genera un caso visual sintético y guarda las figuras
    para el informe y para visualizar cómo el IFT segmenta
    y crea el bosque de caminos óptimos.
    """
    np.random.seed(42)
    # Crear imagen sintética 40x40 con un círculo en el centro
    N = 40
    Y, X = np.ogrid[:N, :N]
    dist_from_center = np.sqrt((X - N//2)**2 + (Y - N//2)**2)
    
    # Imagen base: círculo con intensidad 180, fondo con intensidad 50
    img = np.zeros((N, N), dtype=float)
    img[dist_from_center <= 12] = 180.0
    img[dist_from_center > 12] = 50.0
    
    # Agregar algo de gradiente suave y ruido gaussiano
    noise = np.random.normal(0, 8, (N, N))
    img_noisy = np.clip(img + noise, 0, 255).astype(np.uint8)
    
    # Semillas:
    # Semilla 1: Centro del círculo (Objeto) -> Label 1
    # Semilla 2: 4 esquinas (Fondo) -> Label 2
    seeds = [
        ((N//2, N//2), 1),
        ((3, 3), 2),
        ((3, N-4), 2),
        ((N-4, 3), 2),
        ((N-4, N-4), 2)
    ]
    
    # IFT con f_max
    C = np.full((N, N), np.inf)
    L = np.zeros((N, N), dtype=int)
    P = np.full((N, N), None)
    Q = []
    
    for (r, c), lbl in seeds:
        C[r, c] = 0
        L[r, c] = lbl
        P[r, c] = (r, c)
        heapq.heappush(Q, (0, (r, c)))
        
    while Q:
        cost_p, (pr, pc) = heapq.heappop(Q)
        if cost_p > C[pr, pc]:
            continue
            
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = pr + dr, pc + dc
            if 0 <= nr < N and 0 <= nc < N:
                w_pq = abs(float(img_noisy[pr, pc]) - float(img_noisy[nr, nc]))
                cand_cost = max(cost_p, w_pq)
                if cand_cost < C[nr, nc]:
                    C[nr, nc] = cand_cost
                    L[nr, nc] = L[pr, pc]
                    P[nr, nc] = (pr, pc)
                    heapq.heappush(Q, (cand_cost, (nr, nc)))
                    
    # Graficar resultados
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    
    # 1. Imagen con semillas
    axes[0].imshow(img_noisy, cmap='gray')
    axes[0].set_title("1. Imagen Original con Semillas", fontsize=11, fontweight='bold')
    for (r, c), lbl in seeds:
        color = 'red' if lbl == 1 else 'cyan'
        marker = '*' if lbl == 1 else 's'
        axes[0].scatter(c, r, c=color, s=100, marker=marker, edgecolors='black', label=f'Semilla {lbl}')
    # Eliminar duplicados en leyenda
    handles, labels_leg = axes[0].get_legend_handles_labels()
    by_label = dict(zip(labels_leg, handles))
    axes[0].legend(by_label.values(), by_label.keys(), loc='upper right')
    axes[0].axis('off')
    
    # 2. Magnitud de Gradiente / Pesos locales
    grad_y, grad_x = np.gradient(img_noisy.astype(float))
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    axes[1].imshow(grad_mag, cmap='magma')
    axes[1].set_title("2. Magnitud de Gradiente (Aristas)", fontsize=11, fontweight='bold')
    axes[1].axis('off')
    
    # 3. Mapa de Costos C(v)
    im_cost = axes[2].imshow(C, cmap='viridis')
    axes[2].set_title("3. Mapa de Costos IFT C(v)", fontsize=11, fontweight='bold')
    plt.colorbar(im_cost, ax=axes[2], fraction=0.046, pad=0.04)
    axes[2].axis('off')
    
    # 4. Mapa de Etiquetas L(v) (Segmentación)
    axes[3].imshow(L, cmap='coolwarm')
    axes[3].set_title("4. Segmentación Final L(v)", fontsize=11, fontweight='bold')
    axes[3].axis('off')
    
    plt.tight_layout()
    output_fig = "ift_segmentation_results.png"
    plt.savefig(output_fig, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\nFigura guardada exitosamente como: {output_fig}")

if __name__ == "__main__":
    run_toy_example()
    run_visual_segmentation()
