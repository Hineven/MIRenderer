/*
 * Created: 2026/12/05
 * Author:  hineven
 * See LICENSE for licensing.
 */

#include "registry/block_model.h"

#include <array>

MACROMC_REGISTRY_NAMESPACE_BEGIN

namespace {

bool IsEmpty(const BlockModelBox& box) {
    return box.min[0] >= box.max[0] || box.min[1] >= box.max[1] || box.min[2] >= box.max[2];
}

// The box turned a quarter around the cell centre, clockwise seen from above,
// so that what pointed north points east.
BlockModelBox TurnTowardsEast(const BlockModelBox& box) {
    BlockModelBox out;
    out.min = {static_cast<uint8_t>(kBlockModelUnits - box.max[2]), box.min[1], box.min[0]};
    out.max = {static_cast<uint8_t>(kBlockModelUnits - box.min[2]), box.max[1], box.max[0]};
    return out;
}

// Is the face of boxes[owner] on its plane of `axis`, looking towards
// `positive`, hidden? It is when another box of the model lies in front of it
// and covers it all: two touching boxes against each other, or a face buried
// inside another box. The face spans [a_min, a_max] along (axis + 1) and
// [b_min, b_max] along (axis + 2).
bool IsFaceHidden(const std::vector<BlockModelBox>& boxes, size_t owner, int axis, bool positive,
                  uint8_t a_min, uint8_t a_max, uint8_t b_min, uint8_t b_max) {
    const int a = (axis + 1) % 3;
    const int b = (axis + 2) % 3;
    const BlockModelBox& own = boxes[owner];
    const uint8_t plane = positive ? own.max[axis] : own.min[axis];
    for (size_t i = 0; i < boxes.size(); ++i) {
        if (i == owner) continue;
        const BlockModelBox& other = boxes[i];
        const bool in_front = positive
            ? other.min[axis] <= plane && other.max[axis] > plane
            : other.max[axis] >= plane && other.min[axis] < plane;
        if (in_front && other.min[a] <= a_min && other.max[a] >= a_max
                    && other.min[b] <= b_min && other.max[b] >= b_max) {
            return true;
        }
    }
    return false;
}

// The face of `box` on its plane of `axis`, looking towards `positive`. The
// corners run along (axis + 1) first: (axis + 1) x (axis + 2) points towards
// +axis, so the order is counterclockwise from the front of a positive face.
// A negative face takes the two directions swapped.
BlockModelQuad MakeQuad(const BlockModelBox& box, int axis, bool positive, uint16_t texture) {
    const int first = positive ? (axis + 1) % 3 : (axis + 2) % 3;
    const int second = positive ? (axis + 2) % 3 : (axis + 1) % 3;
    BlockModelQuad quad;
    quad.texture = texture;
    // BlockFace lists the positive face of an axis before its negative one.
    quad.face = static_cast<BlockFace>(axis * 2 + (positive ? 0 : 1));
    for (int k = 0; k < 4; ++k) {
        std::array<uint8_t, 3>& corner = quad.corners[k];
        for (int c = 0; c < 3; ++c) corner[c] = box.min[c];
        corner[axis] = positive ? box.max[axis] : box.min[axis];
        corner[first] = (k == 1 || k == 2) ? box.max[first] : box.min[first];
        corner[second] = (k >= 2) ? box.max[second] : box.min[second];
    }
    return quad;
}

// Appends the faces of the union of `boxes` that lie on its surface.
void AppendSurfaceFaces(const std::vector<BlockModelBox>& boxes, uint16_t texture,
                        std::vector<BlockModelQuad>& out) {
    for (size_t i = 0; i < boxes.size(); ++i) {
        const BlockModelBox& box = boxes[i];
        for (int axis = 0; axis < 3; ++axis) {
            const int a = (axis + 1) % 3;
            const int b = (axis + 2) % 3;
            // A flat box has no faces.
            if (box.min[axis] == box.max[axis] || box.min[a] == box.max[a]
                || box.min[b] == box.max[b]) {
                continue;
            }
            for (int sign = 0; sign < 2; ++sign) {
                const bool positive = sign == 0;
                if (IsFaceHidden(boxes, i, axis, positive, box.min[a], box.max[a], box.min[b], box.max[b])) {
                    continue;
                }
                out.push_back(MakeQuad(box, axis, positive, texture));
            }
        }
    }
}

} // namespace

BlockShapeSet MakeCrossCollisionShapes(const CrossCollisionShape& shape) {
    // The bars of each direction, north first.
    std::array<std::vector<BlockModelBox>, 4> bars;
    for (const BlockModelBox& bar : shape.bars) {
        BlockModelBox box = bar;
        for (auto& turned : bars) {
            turned.push_back(box);
            box = TurnTowardsEast(box);
        }
    }

    BlockShapeSet set;
    set.key_kind = BlockShapeKeyKind::kHorizontalConnections;
    set.variants.resize(kHorizontalConnectionKeyCount);
    for (uint8_t key = 0; key < kHorizontalConnectionKeyCount; ++key) {
        std::vector<BlockModelBox> boxes;
        if (!IsEmpty(shape.post)) boxes.push_back(shape.post);
        for (int direction = 0; direction < 4; ++direction) {
            if ((key & (1u << direction)) != 0) {
                boxes.insert(boxes.end(), bars[direction].begin(), bars[direction].end());
            }
        }
        AppendSurfaceFaces(boxes, shape.texture, set.variants[key].quads);
    }
    return set;
}

MACROMC_REGISTRY_NAMESPACE_END
