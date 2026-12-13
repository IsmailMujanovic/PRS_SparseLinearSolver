#pragma once

// Software-prefetch controls for the sparse numeric kernel.
//
// The prefetch path is compiled out completely when PRS_ENABLE_PREFETCH is 0,
// so the baseline binary is built from the same sources without any runtime
// branch or extra work.
//
// PRS_PREFETCH_SITES is a bitmask; each bit enables prefetching in one loop:
//   0x01  cmod inner loop: prefetch the w[row] write destination
//   0x02  cmod outer loop: prefetch the L column of the next rowlist entry
//   0x04  scatter PAPt -> w: prefetch the w[row] write destination
//   0x08  gather w -> L: prefetch the w[row] read source
//   0x10  solve: prefetch y[row] in forward/backward substitution
//   0x20  rowlist construction: prefetch the next rowlist header
//
// PRS_PREFETCH_WRITE_HINT selects prefetchw (1, default) or prefetcht0 (0)
// for the read-modify-write destinations.

#ifndef PRS_ENABLE_PREFETCH
#define PRS_ENABLE_PREFETCH 0
#endif

#ifndef PRS_PREFETCH_DISTANCE
#define PRS_PREFETCH_DISTANCE 8
#endif

#ifndef PRS_PREFETCH_SITES
#define PRS_PREFETCH_SITES 0x01
#endif

#ifndef PRS_PREFETCH_WRITE_HINT
#define PRS_PREFETCH_WRITE_HINT 1
#endif

#define PRS_PF_CMOD_INNER 0x01
#define PRS_PF_CMOD_OUTER 0x02
#define PRS_PF_SCATTER    0x04
#define PRS_PF_GATHER     0x08
#define PRS_PF_SOLVE      0x10
#define PRS_PF_ROWLIST    0x20

#define PRS_PREFETCH_ENABLED(site) \
    (PRS_ENABLE_PREFETCH && (((PRS_PREFETCH_SITES) & (site)) != 0))

#if PRS_ENABLE_PREFETCH
#  if defined(__GNUC__) || defined(__clang__)
#    define PRS_PREFETCH_READ(addr) __builtin_prefetch((addr), 0, 3)
#    if PRS_PREFETCH_WRITE_HINT
#      define PRS_PREFETCH_WRITE(addr) __builtin_prefetch((addr), 1, 3)
#    else
#      define PRS_PREFETCH_WRITE(addr) __builtin_prefetch((addr), 0, 3)
#    endif
#  elif defined(_MSC_VER)
#    include <xmmintrin.h>
#    define PRS_PREFETCH_READ(addr) \
        _mm_prefetch(reinterpret_cast<const char*>(addr), _MM_HINT_T0)
#    define PRS_PREFETCH_WRITE(addr) \
        _mm_prefetch(reinterpret_cast<const char*>(addr), _MM_HINT_T0)
#  else
#    define PRS_PREFETCH_READ(addr) ((void)0)
#    define PRS_PREFETCH_WRITE(addr) ((void)0)
#  endif
#else
#  define PRS_PREFETCH_READ(addr) ((void)0)
#  define PRS_PREFETCH_WRITE(addr) ((void)0)
#endif
