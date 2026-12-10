#ifndef TULPA_DRAW_SCHEDULE_H
#define TULPA_DRAW_SCHEDULE_H

namespace tulpa {

// The first post-warmup iteration is row zero. Each row thereafter is thin
// iterations apart; warmup is non-negative and thin is positive.
struct DrawSchedule {
    int warmup, thin;

    int count(int iterations) const {
        return iterations <= warmup ? 0 : 1 + (iterations - warmup - 1) / thin;
    }

    int row(int iteration) const {
        if (iteration < warmup) return -1;
        const int offset = iteration - warmup;
        return offset % thin == 0 ? offset / thin : -1;
    }
};

} // namespace tulpa

#endif
