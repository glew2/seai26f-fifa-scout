"""rand.py: Park-Miller PRNG, ported from ezr-lib.lua so a seeded
stream produces the exact same numbers as the Lua version."""
from math import floor

Seed = 1234567891

def srand(n=1234567891):
  global Seed
  Seed = floor(n) % 2147483647
  if Seed <= 0: Seed += 2147483646

def rand(lo=None, hi=None):
  global Seed
  Seed = (16807 * Seed) % 2147483647
  x = Seed / 2147483647
  if lo is None: return x
  if hi is None: lo, hi = 1, lo
  return lo + floor(x * (hi - lo + 1))

if __name__ == "__main__":
  srand()
  for _ in range(20): print(rand())
