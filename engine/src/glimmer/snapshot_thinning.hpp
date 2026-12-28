#pragma once
#include <algorithm>
#include <cstddef>
#include <vector>

namespace glimmer_thin {

// A snapshot can only resume from near its own end, so a newer one never fully
// replaces an older one. Thin a conversation instead: keep the newest, plus
// older ones spaced at most `stride` tokens apart.
//
// Returns indices into `all`, highest first, that may be erased when `incoming`
// is stored. Never picks shared checkpoints (is_boundary), snapshots that were
// resumed from (hot), or anything that is not a strict prefix of `incoming`.
template <class Snap>
std::vector<std::size_t> thinnable(const std::vector<Snap>& all, const Snap& incoming, int stride) {
    std::vector<std::size_t> out;
    if (stride <= 0 || incoming.is_boundary) return out;
    const auto prefix_of = [](const Snap& a, const Snap& b) {
        return a.snap_pos < b.snap_pos &&
               std::equal(a.tokens.begin(), a.tokens.begin() + a.snap_pos, b.tokens.begin());
    };
    for (std::size_t i = all.size(); i-- > 0;) {
        const Snap& old = all[i];
        if (old.is_boundary || old.hot || !prefix_of(old, incoming)) continue;
        // Erase only if an earlier point of the same conversation stays within reach.
        for (const Snap& anchor : all) {
            if (incoming.snap_pos - anchor.snap_pos <= stride && prefix_of(anchor, old)) {
                out.push_back(i);
                break;
            }
        }
    }
    return out;
}

}  // namespace glimmer_thin
