#!/usr/bin/env python3
"""EM algorithm for 1D Gaussian Mixture Model."""
import math, random

def gaussian_pdf(x, mu, sigma):
    return math.exp(-0.5*((x-mu)/sigma)**2) / (sigma*math.sqrt(2*math.pi))

def em_gmm(data, k=2, max_iter=100, tol=1e-6):
    n = len(data)
    # Initialize
    mus = [data[random.randint(0,n-1)] for _ in range(k)]
    sigmas = [1.0]*k; pis = [1/k]*k
    for _ in range(max_iter):
        # E-step
        resp = [[0]*k for _ in range(n)]
        for i in range(n):
            total = sum(pis[j]*gaussian_pdf(data[i],mus[j],sigmas[j]) for j in range(k))
            for j in range(k):
                resp[i][j] = pis[j]*gaussian_pdf(data[i],mus[j],sigmas[j]) / max(total, 1e-300)
        # M-step
        old_mus = list(mus)
        for j in range(k):
            nk = sum(resp[i][j] for i in range(n))
            if nk < 1e-10: continue
            mus[j] = sum(resp[i][j]*data[i] for i in range(n)) / nk
            sigmas[j] = math.sqrt(sum(resp[i][j]*(data[i]-mus[j])**2 for i in range(n)) / nk)
            sigmas[j] = max(sigmas[j], 0.01)
            pis[j] = nk / n
        if max(abs(mus[j]-old_mus[j]) for j in range(k)) < tol: break
    return mus, sigmas, pis

def main():
    random.seed(42)
    data = [random.gauss(0,1) for _ in range(100)] + [random.gauss(5,1) for _ in range(100)]
    mus, sigmas, pis = em_gmm(data, k=2)
    print(f"Means: {[f'{m:.2f}' for m in sorted(mus)]}")

if __name__ == "__main__": main()
