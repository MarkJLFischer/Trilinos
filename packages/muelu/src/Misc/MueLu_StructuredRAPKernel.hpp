// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// @HEADER

#ifndef MUELU_STRUCTUREDRAPKERNEL_HPP
#define MUELU_STRUCTUREDRAPKERNEL_HPP

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <Kokkos_Core.hpp>
#include <KokkosKernels_ArithTraits.hpp>
#include <Teuchos_Array.hpp>
#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_ParameterList.hpp>
#include <Teuchos_TestForException.hpp>
#include <Teuchos_TimeMonitor.hpp>
#include <Xpetra_ImportFactory.hpp>
#include <Xpetra_MapFactory.hpp>
#include <Xpetra_Matrix.hpp>
#include <Xpetra_MatrixFactory.hpp>
#include <Xpetra_VectorFactory.hpp>

#include "MueLu_Behavior.hpp"

namespace MueLu {
namespace Details {

/**
 * Specialized numeric kernel for one-, two-, and three-dimensional structured RAP.
 *
 * The implemented path supports order-zero and order-one interpolation.
 * Its numeric plan is generated from the detected fine stencil and sparse graphs.
 */
template <class Scalar, class LocalOrdinal, class GlobalOrdinal, class Node>
class StructuredRAPKernel {
 public:
  using Matrix = Xpetra::Matrix<Scalar, LocalOrdinal, GlobalOrdinal, Node>;

 private:
  using LO          = LocalOrdinal;
  using device_type = typename Node::device_type;
  using lo_view     = Kokkos::View<LocalOrdinal*, device_type>;
  using scalar_view = Kokkos::View<Scalar*, device_type>;
  using uint32_view = Kokkos::View<uint32_t*, device_type>;
  using GIDVector   = Xpetra::Vector<GlobalOrdinal, LO, GlobalOrdinal, Node>;
  using GIDView     = typename GIDVector::dual_view_type::t_dev_const_um;
  using Import      = Xpetra::Import<LO, GlobalOrdinal, Node>;
  using Map         = Xpetra::Map<LO, GlobalOrdinal, Node>;

  using execution_space = typename device_type::execution_space;
  using xyz = Kokkos::Array<LO, 3>;

  KOKKOS_INLINE_FUNCTION
  static LocalOrdinal coarseAnchor(const LocalOrdinal coarse,
                                   const LocalOrdinal numFine,
                                   const LocalOrdinal numCoarse,
                                   const LocalOrdinal rate) {
    return coarse + 1 == numCoarse ? numFine - 1 : coarse * rate;
  }

  // Inclusive fine-coordinate range belonging to an order-zero coarse node.
  // Keep the midpoint tie on the lower coarse node, including the short end interval.
  KOKKOS_INLINE_FUNCTION
  static Kokkos::Array<LO, 2> aggregateBounds(LO coarse, LO numFine,
                                              LO numCoarse, LO rate) {
    const LO anchor   = coarseAnchor(coarse, numFine, numCoarse, rate);
    const LO previous = coarse == 0 ? LO(0) : coarseAnchor(coarse - 1, numFine, numCoarse, rate);
    const LO next     = coarse + 1 == numCoarse ? numFine - 1
                                                : coarseAnchor(coarse + 1, numFine, numCoarse, rate);
    return {{coarse == 0 ? LO(0) : previous + (anchor - previous) / 2 + 1,
             coarse + 1 == numCoarse ? numFine - 1 : anchor + (next - anchor) / 2}};
  }

  // Inclusive support of a piecewise-linear coarse basis function.
  KOKKOS_INLINE_FUNCTION
  static Kokkos::Array<LO, 2> linearSupportBounds(LO coarse, LO numFine,
                                                  LO numCoarse, LO rate) {
    return {{coarse == 0 ? LO(0) : coarseAnchor(coarse - 1, numFine, numCoarse, rate),
             coarse + 1 == numCoarse ? numFine - 1
                                     : coarseAnchor(coarse + 1, numFine, numCoarse, rate)}};
  }

  // Called only inside the nonzero support of the coarse basis function.
  KOKKOS_INLINE_FUNCTION
  static Scalar linearBasisWeight(const xyz& fine, const xyz& coarse, const xyz& fineNodes,
                                  const xyz& coarseNodes, const xyz& rate, int dims) {
    Scalar weight = Scalar(1);
    for (int d = 0; d < dims; ++d) {
      const LO anchor = coarseAnchor(coarse[d], fineNodes[d], coarseNodes[d], rate[d]);
      if (fine[d] == anchor)
        continue;
      const LO side = fine[d] < anchor ? -1 : 1;
      const LO edge = coarseAnchor(coarse[d] + side, fineNodes[d], coarseNodes[d], rate[d]);
      weight *= Scalar(side * (edge - fine[d])) / Scalar(side * (edge - anchor));
    }
    return weight;
  }

  static size_t boundaryClass(LO coarse, LO numCoarse,
                              size_t leftDepth, size_t rightDepth) {
    const size_t left  = static_cast<size_t>(coarse);
    const size_t right = static_cast<size_t>(numCoarse - coarse - 1);
    return left < leftDepth ? left
                            : (right < rightDepth ? leftDepth + rightDepth - right : leftDepth);
  }

  KOKKOS_INLINE_FUNCTION
  static LocalOrdinal constantInterpolationCoarse(
      const LocalOrdinal fine,
      const LocalOrdinal numFine,
      const LocalOrdinal rate) {
    const LO last = (numFine - 1) % rate;
    const LO width = fine >= numFine - last ? last : rate;
    return fine / rate + (fine % rate > width / 2);
  }

  KOKKOS_INLINE_FUNCTION
  static xyz coordinates(LO node, const xyz& shape) {
    return {{node % shape[0], (node / shape[0]) % shape[1], node / (shape[0] * shape[1])}};
  }

  KOKKOS_INLINE_FUNCTION
  static LO nodeIndex(const xyz& point, const xyz& shape) {
    return point[0] + shape[0] * (point[1] + shape[1] * point[2]);
  }

 public:
  // CUDA extended lambdas require captured nested types to be public.
  struct AxisClassMap {
    lo_view boundaryClasses;
    LO numCoordinates = 0;
    LO leftCount      = 0;
    LO rightCount     = 0;
    LO interiorClass  = 0;

    KOKKOS_INLINE_FUNCTION
    LO operator()(const LO coordinate) const {
      if (coordinate < leftCount)
        return boundaryClasses(coordinate);
      const LO rightBegin = numCoordinates - rightCount;
      if (coordinate >= rightBegin)
        return boundaryClasses(leftCount + coordinate - rightBegin);
      return interiorClass;
    }

    KOKKOS_INLINE_FUNCTION
    bool isInterior(const LO coordinate) const {
      return coordinate >= leftCount &&
             coordinate < numCoordinates - rightCount;
    }
  };

  struct NumericPlan {
    xyz fine, coarse, rate;
    int dims, order;
    LO dofs;
    size_t width;
    Kokkos::Array<AxisClassMap, 3> classes;
    Kokkos::Array<size_t, 3> sizes;
    uint32_view offsets, nodes, entries, direct;
    scalar_view weights;

    // Offsets are valid only for the same pair of CRS graphs.
    size_t aNnz, acNnz;
    const void *aRows, *aColumns, *acRows, *acColumns;

    struct Location {
      LO first;
      size_t index;
      bool interior;
    };

    template <bool Linear>
    KOKKOS_INLINE_FUNCTION Location locate(LO node) const {
      const xyz point = coordinates(node, coarse);
      xyz origin;
      size_t index = 0;
      bool interior = true;
      for (int d = 2; d >= 0; --d) {
        if (d < dims)
          interior = interior && classes[d].isInterior(point[d]);
        origin[d] = Linear ? linearSupportBounds(point[d], fine[d], coarse[d], rate[d])[0]
                           : aggregateBounds(point[d], fine[d], coarse[d], rate[d])[0];
        index = index * sizes[d] + classes[d](point[d]);
      }
      return {nodeIndex(origin, fine), index, interior};
    }
  };

  // A nodal entry must represent a contiguous dense block in every component row.
  template <class Graph>
  static bool hasDenseBlocks(const execution_space& exec, const Graph& graph, LO dofs) {
    if (dofs == 1)
      return true;
    if constexpr (Node::is_gpu)
      return hasDenseBlocksGPU(exec, graph, dofs);
    else {
      switch (dofs) {
        case 2: return hasDenseBlocksCPU<2>(exec, graph, dofs);
        case 3: return hasDenseBlocksCPU<3>(exec, graph, dofs);
        default: return hasDenseBlocksCPU<0>(exec, graph, dofs);
      }
    }
  }

  template <int BlockSize, class Graph>
  static bool hasDenseBlocksCPU(const execution_space& exec, const Graph& graph, LO dofs) {
    const LO n = BlockSize ? BlockSize : dofs;
    const size_t numNodes = (graph.row_map.extent(0) - 1) / n;
    size_t invalid = 0;
    Kokkos::parallel_reduce(
        "StructuredRAP: check nodal blocks", Kokkos::RangePolicy<execution_space>(exec, 0, numNodes),
        [=](size_t node, size_t& count) {
          const size_t row = node * n;
          const size_t start = graph.row_map(row);
          const size_t length = graph.row_map(row + 1) - start;
          for (LO d = 1; d < n; ++d) {
            if (graph.row_map(row + d + 1) - graph.row_map(row + d) != length) {
              ++count;
              return;
            }
          }
          if (length % n != 0) {
            ++count;
            return;
          }
          for (size_t j = start; j < start + length; j += n) {
            const LO column = graph.entries(j);
            if (column % n != 0) {
              ++count;
              return;
            }
            for (LO d = 0; d < n; ++d)
              for (LO c = 0; c < n; ++c)
                if (graph.entries(j + d * length + c) != column + c) {
                  ++count;
                  return;
                }
          }
        }, invalid);
    return invalid == 0;
  }

  template <class Graph>
  static bool hasDenseBlocksGPU(const execution_space& exec, const Graph& graph, LO dofs) {
    // Adjacent team members check adjacent columns of the same block row.
    using policy = Kokkos::TeamPolicy<execution_space>;
    const size_t numNodes = (graph.row_map.extent(0) - 1) / dofs;
    size_t invalid = 0;
    Kokkos::parallel_reduce(
        "StructuredRAP: check nodal blocks", policy(exec, numNodes, Kokkos::AUTO),
        KOKKOS_LAMBDA(const typename policy::member_type& team, size_t& count) {
          const LO row = team.league_rank() * dofs;
          const size_t start = graph.row_map(row);
          const size_t length = graph.row_map(row + 1) - start;
          if (length % dofs != 0) {
            ++count;
            return;
          }
          for (LO d = 0; d < dofs; ++d) {
            const size_t begin = graph.row_map(row + d);
            if (graph.row_map(row + d + 1) - begin != length) {
              ++count;
              return;
            }
            for (size_t j = team.team_rank(); j < length; j += team.team_size()) {
              const LO component = j % dofs;
              const LO column = graph.entries(start + j - component);
              if (column % dofs != 0 || graph.entries(begin + j) != column + component) {
                ++count;
                return;
              }
            }
          }
        }, invalid);
    return invalid == 0;
  }

  // Group coordinates with the same support, boundary truncation and stencil.
  static AxisClassMap buildAxis(LO numFine, LO numCoarse, LO rate, int minOffset,
                                int maxOffset, int order, std::vector<LO>& representatives) {
    const size_t leftDepth = std::max(0, -minOffset);
    const size_t rightDepth = std::max(0, maxOffset);
    std::vector<std::vector<int>> signatures;
    std::vector<int> signature;
    auto aggregateClass = [&](const LO coarse) {
      const auto bounds  = order == 0
                               ? aggregateBounds(coarse, numFine, numCoarse, rate)
                               : linearSupportBounds(coarse, numFine, numCoarse, rate);
      const LO fineBegin = bounds[0], fineEnd = bounds[1];
      signature.clear();
      signature.push_back(static_cast<int>(
          boundaryClass(coarse, numCoarse, leftDepth, rightDepth)));
      for (LO fine = fineBegin; fine <= fineEnd; ++fine) {
        LO fineCoarse = LO(0);
        if (order == 0) {
          fineCoarse = constantInterpolationCoarse(fine, numFine, rate);
          signature.push_back(static_cast<int>(boundaryClass(
              fineCoarse, numCoarse, leftDepth, rightDepth)));
        } else {
          signature.push_back(static_cast<int>(fine - coarseAnchor(
              coarse, numFine, numCoarse, rate)));
        }
        for (int offset = minOffset; offset <= maxOffset; ++offset) {
          const LO neighbor = fine + static_cast<LO>(offset);
          const bool valid  = neighbor >= LO(0) && neighbor < numFine;
          signature.push_back(valid);
          if (order == 0) {
            const LO delta = valid ? constantInterpolationCoarse(neighbor, numFine, rate) - fineCoarse : 0;
            signature.push_back(static_cast<int>(delta));
          } else if (valid && numCoarse > 1) {
            LO lower = neighbor / rate;
            if (lower + 1 >= numCoarse)
              lower = numCoarse - 2;
            const LO left  = coarseAnchor(lower, numFine, numCoarse, rate);
            const LO right = coarseAnchor(lower + 1, numFine, numCoarse, rate);
            signature.push_back(static_cast<int>(lower - coarse));
            signature.push_back(static_cast<int>(neighbor - left));
            signature.push_back(static_cast<int>(right - left));
          }
        }
      }
      const auto found = std::find(signatures.begin(), signatures.end(), signature);
      if (found != signatures.end())
        return static_cast<LO>(found - signatures.begin());
      signatures.push_back(signature);
      representatives.push_back(coarse);
      return static_cast<LO>(representatives.size() - 1);
    };

    AxisClassMap result;
    result.numCoordinates  = numCoarse;
    const LO explicitLimit = static_cast<LO>(
        2 * (leftDepth + rightDepth + size_t(3)));
    std::vector<LO> leftClasses, rightClasses;
    if (numCoarse <= explicitLimit) {
      result.leftCount = numCoarse;
      leftClasses.reserve(static_cast<size_t>(numCoarse));
      for (LO coarse = 0; coarse < numCoarse; ++coarse)
        leftClasses.push_back(aggregateClass(coarse));
    } else {
      const LO representative = numCoarse / LO(2);
      result.interiorClass    = aggregateClass(representative);
      for (LO coarse = 0; coarse < representative; ++coarse) {
        const LO id = aggregateClass(coarse);
        if (id == result.interiorClass)
          break;
        leftClasses.push_back(id);
      }
      for (LO coarse = numCoarse - 1; coarse > representative; --coarse) {
        const LO id = aggregateClass(coarse);
        if (id == result.interiorClass)
          break;
        rightClasses.push_back(id);
      }
      std::reverse(rightClasses.begin(), rightClasses.end());
      result.leftCount  = static_cast<LO>(leftClasses.size());
      result.rightCount = static_cast<LO>(rightClasses.size());
    }

    result.boundaryClasses = lo_view(
        Kokkos::ViewAllocateWithoutInitializing(
            "StructuredRAP: compact axis aggregate classes"),
        leftClasses.size() + rightClasses.size());
    auto host    = Kokkos::create_mirror_view(result.boundaryClasses);
    size_t entry = 0;
    for (const LO id : leftClasses)
      host(entry++) = id;
    for (const LO id : rightClasses)
      host(entry++) = id;
    Kokkos::deep_copy(result.boundaryClasses, host);
    return result;
  }

  template <class FineStencil>
  static lo_view buildRepresentatives(const FineStencil& stencil, NumericPlan& plan) {
    std::vector<LO> axes[3];
    for (int d = 0; d < 3; ++d) {
      int low = 1, high = -1;
      for (const auto& offset : stencil.stencilOffsets) {
        const int delta = d == 0 ? offset.x : (d == 1 ? offset.y : offset.z);
        low = std::min(low, delta);
        high = std::max(high, delta);
      }
      plan.classes[d] = buildAxis(plan.fine[d], plan.coarse[d], plan.rate[d],
                                  low, high, plan.order, axes[d]);
      plan.sizes[d] = axes[d].size();
    }
    lo_view nodes(Kokkos::ViewAllocateWithoutInitializing("StructuredRAP: representative nodes"),
                  plan.sizes[0] * plan.sizes[1] * plan.sizes[2]);
    auto host = Kokkos::create_mirror_view(nodes);
    size_t i = 0;
    for (LO z : axes[2])
      for (LO y : axes[1])
        for (LO x : axes[0])
          host(i++) = nodeIndex(xyz{{x, y, z}}, plan.coarse);
    Kokkos::deep_copy(nodes, host);
    return nodes;
  }

  // Keep the importer's receive order, even when A's column map interleaves
  // owned and ghost columns. Only remote rows need new storage.
  static Teuchos::RCP<const Import> remoteImport(const Import& importer) {
    const auto target = importer.getTargetMap();
    const auto lids = importer.getRemoteLIDs();
    Teuchos::Array<GlobalOrdinal> gids(lids.size());
    for (decltype(gids.size()) i = 0; i < gids.size(); ++i)
      gids[i] = target->getGlobalElement(lids[i]);
    const auto ghosts = Xpetra::MapFactory<LO, GlobalOrdinal, Node>::Build(
        target->lib(), Teuchos::OrdinalTraits<Xpetra::global_size_t>::invalid(),
        gids(), target->getIndexBase(), target->getComm());
    return importer.createRemoteOnlyImport(ghosts);
  }

  static Teuchos::RCP<GIDVector> importCoarseIDs(const execution_space& exec,
                                                 const Matrix& P, const Import& remote) {
    using Factory = Xpetra::VectorFactory<GlobalOrdinal, LO, GlobalOrdinal, Node>;
    // The source must have P's row map, but the remote-only importer reads
    // just the exported entries. An entry can be requested by several ranks.
    auto source = Factory::Build(P.getRowMap(), false);
    auto ghosts = Factory::Build(remote.getTargetMap(), false);
    const auto exports = remote.getExportLIDs();
    if (exports.size() != 0) {
      std::vector<LO> unique(exports.begin(), exports.end());
      std::sort(unique.begin(), unique.end());
      unique.erase(std::unique(unique.begin(), unique.end()), unique.end());
      lo_view rows(Kokkos::ViewAllocateWithoutInitializing("StructuredRAP: export rows"), unique.size());
      auto host = Kokkos::create_mirror_view(rows);
      std::copy(unique.begin(), unique.end(), host.data());
      Kokkos::deep_copy(rows, host);
      const auto ids = source->getLocalViewDevice(Tpetra::Access::OverwriteAll);
      const auto columns = P.getColMap()->getLocalMap();
      const auto entries = P.getLocalMatrixDevice().graph.entries;
      Kokkos::parallel_for(
          "StructuredRAP: extract exported coarse IDs", Kokkos::RangePolicy<execution_space>(exec, 0, rows.extent(0)),
          KOKKOS_LAMBDA(LO i) {
            const LO row = rows(i);
            ids(row, 0) = columns.getGlobalElement(entries(row));
          });
      exec.fence("StructuredRAP: exported coarse IDs ready");
    }
    ghosts->doImport(*source, remote, Xpetra::INSERT);
    return ghosts;
  }

  // Constant interpolation uses scalar CRS slots. Linear interpolation shares
  // a slot across a dense nodal block and stores a weight per contribution.
  template <bool Linear, class Graph>
  static void buildPlan(const execution_space& exec, const Graph& a, const Graph& ac,
                        const Matrix& P, const Matrix& Ac, bool mapped, const Map& fineColumns,
                        const Matrix& ghostP, const Map& ghostRows,
                        const lo_view& representatives, NumericPlan& plan,
                        GIDView coarseIDs = GIDView()) {
    using policy = Kokkos::RangePolicy<execution_space, Kokkos::IndexType<size_t>>;
    const auto interpolation = P.getLocalMatrixDevice();
    const auto pColumns = P.getColMap()->getLocalMap();
    const auto fineMap = fineColumns.getLocalMap();
    const auto ownedMap = P.getRowMap()->getLocalMap();
    const auto remoteMap = ghostRows.getLocalMap();
    const auto remoteP = ghostP.getLocalMatrixDevice();
    const auto remoteColumns = ghostP.getColMap()->getLocalMap();
    const LO invalid = Teuchos::OrdinalTraits<LO>::invalid();
    const auto acColumns = Ac.getColMap()->getLocalMap();
    const LO dofs = plan.dofs;
    const LO stride = Linear ? dofs : 1;
    const LO rows = Linear ? 1 : dofs;
    const size_t width = plan.width;
    const size_t buckets = representatives.extent(0) * rows * width;
    const xyz fine = plan.fine, coarse = plan.coarse, rate = plan.rate;
    const int dims = plan.dims;
    constexpr size_t limit = std::numeric_limits<uint32_t>::max();
    Kokkos::View<size_t*, device_type> counts("StructuredRAP: contribution counts", buckets + 1);
    plan.offsets = uint32_view(Kokkos::ViewAllocateWithoutInitializing("StructuredRAP: offsets"), buckets + 1);

    // Count and fill in the same CRS order. The scan assigns disjoint ranges.
    for (bool fill : {false, true}) {
      Kokkos::parallel_for(
          fill ? "StructuredRAP: fill plan" : "StructuredRAP: count contributions",
          policy(exec, 0, buckets), KOKKOS_LAMBDA(const size_t bucket) {
            const size_t planRow = bucket / width;
            const LO node = representatives(planRow / rows);
            const LO component = planRow % rows;
            const LO row = node * dofs + component;
            const size_t slot = ac.row_map(row) + (bucket % width) * stride;
            if (slot >= ac.row_map(row + 1))
              return;
            const LO column = ac.entries(slot);
            const GlobalOrdinal targetGID = mapped ? acColumns.getGlobalElement(column) : GlobalOrdinal(0);
            const bool compact = !Linear && coarseIDs.extent(0) != 0;
            const LO targetColumn = mapped ? pColumns.getLocalElement(targetGID) : column;
            const LO remoteColumn = mapped && !compact ? remoteColumns.getLocalElement(targetGID) : invalid;
            const xyz source = coordinates(node, coarse);
            const xyz target = mapped ? source : coordinates(column / dofs, coarse);
            xyz origin, lower, upper, left, right;
            for (int d = 0; d < 3; ++d) {
              // Linear support includes two zero-weight endpoints at neighboring anchors.
              auto support = [&](LO c) {
                return Linear ? linearSupportBounds(c, fine[d], coarse[d], rate[d])
                              : aggregateBounds(c, fine[d], coarse[d], rate[d]);
              };
              const auto s = support(source[d]);
              origin[d] = s[0];
              lower[d] = s[0] + (Linear && source[d] > 0);
              upper[d] = s[1] - (Linear && source[d] + 1 < coarse[d]);
              if (mapped)
                continue;
              const auto t = support(target[d]);
              left[d] = t[0] + (Linear && target[d] > 0);
              right[d] = t[1] - (Linear && target[d] + 1 < coarse[d]);
              // Only radius-one neighbors can reach the target support.
              lower[d] = Kokkos::max(lower[d], LO(left[d] - 1));
              upper[d] = Kokkos::min(upper[d], LO(right[d] + 1));
            }
            const LO first = nodeIndex(origin, fine);
            const size_t base = a.row_map(first * dofs + component);
            size_t pos = fill ? plan.offsets(bucket) : 0;
            for (LO z = lower[2]; z <= upper[2]; ++z)
              for (LO y = lower[1]; y <= upper[1]; ++y)
                for (LO x = lower[0]; x <= upper[0]; ++x) {
                  const xyz p{{x, y, z}};
                  const LO i = nodeIndex(p, fine);
                  const LO r = i * dofs + component;
                  const size_t begin = a.row_map(r);
                  const size_t end = a.row_map(r + 1);
                  for (size_t j = begin; j < end; j += stride) {
                    const LO col = a.entries(j);
                    Scalar weight = Scalar(0);
                    if (mapped) {
                      const GlobalOrdinal gid = fineMap.getGlobalElement(col);
                      const LO owned = ownedMap.getLocalElement(gid);
                      const bool ghost = owned == invalid;
                      const LO pRow = ghost ? remoteMap.getLocalElement(gid) : owned;
                      if (compact) {
                        if (ghost ? coarseIDs(pRow, 0) != targetGID
                                  : interpolation.graph.entries(pRow) != targetColumn)
                          continue;
                      } else {
                        const auto& matrix = ghost ? remoteP : interpolation;
                        const LO wanted = ghost ? remoteColumn : targetColumn;
                        size_t k = matrix.graph.row_map(pRow);
                        const size_t last = matrix.graph.row_map(pRow + 1);
                        while (k < last && matrix.graph.entries(k) != wanted)
                          ++k;
                        if (k == last)
                          continue;
                        if (Linear && fill)
                          weight = matrix.values(k);
                      }
                    } else {
                      if (!Linear && col % dofs != column % dofs)
                        continue;
                      const xyz q = coordinates(col / dofs, fine);
                      if (q[0] < left[0] || q[0] > right[0] ||
                          q[1] < left[1] || q[1] > right[1] ||
                          q[2] < left[2] || q[2] > right[2])
                        continue;
                      if (Linear && fill)
                        weight = linearBasisWeight(q, target, fine, coarse, rate, dims);
                    }
                    if (fill) {
                      plan.nodes(pos) = i - first;
                      plan.direct(pos) = j - base;
                      plan.entries(pos) = j - begin;
                      if constexpr (Linear)
                        plan.weights(pos) = linearBasisWeight(p, source, fine, coarse, rate, dims) * weight;
                    } else if (j - base > limit || size_t(i - first) > limit) {
                      counts(bucket) = limit + 1;
                      return;
                    }
                    ++pos;
                  }
                }
            if (!fill)
              counts(bucket) = pos;
          });
      if (fill)
        break;
      size_t total = 0;
      Kokkos::parallel_scan(
          "StructuredRAP: scan offsets", policy(exec, 0, buckets + 1),
          KOKKOS_LAMBDA(const size_t i, size_t& sum, const bool final) {
            if (final)
              plan.offsets(i) = sum;
            sum += counts(i);
          }, total);
      TEUCHOS_TEST_FOR_EXCEPTION(total > limit, std::overflow_error,
                                 "StructuredRAP contribution offset exceeds 32 bits.");
      plan.nodes = uint32_view(Kokkos::ViewAllocateWithoutInitializing("StructuredRAP: fine nodes"), total);
      plan.entries = uint32_view(Kokkos::ViewAllocateWithoutInitializing("StructuredRAP: entries"), total);
      plan.direct = uint32_view(Kokkos::ViewAllocateWithoutInitializing("StructuredRAP: direct offsets"), total);
      if constexpr (Linear)
        plan.weights = scalar_view(Kokkos::ViewAllocateWithoutInitializing("StructuredRAP: weights"), total);
    }
  }

  // One CPU worker owns all component rows of a coarse node. BlockSize zero
  // tiles arbitrary block sizes to keep the accumulator storage bounded.
  template <int BlockSize, class LocalMatrix>
  static void runNodalProductCPU(const execution_space& exec, size_t numNodes,
                                 const LocalMatrix& a, const LocalMatrix& ac, const NumericPlan& plan) {
    using value_type = typename decltype(a.values)::non_const_value_type;
    const auto zero = KokkosKernels::ArithTraits<value_type>::zero();
    const LO n = BlockSize ? BlockSize : plan.dofs;
    Kokkos::parallel_for(
        "StructuredRAP: nodal P^T A P", Kokkos::RangePolicy<execution_space>(exec, 0, numNodes),
        [=](LO node) {
          const auto loc = plan.template locate<true>(node);
          const size_t begin = ac.graph.row_map(node * n);
          const size_t length = ac.graph.row_map(node * n + 1) - begin;
          auto compute = [&](auto direct) {
            constexpr bool Direct = decltype(direct)::value;
            constexpr LO tile = BlockSize ? BlockSize : 4;
            for (LO r = 0; r < n; r += tile) {
              const LO nr = std::min(tile, LO(n - r));
              size_t base[tile];
              if constexpr (Direct)
                for (LO d = 0; d < nr; ++d)
                  base[d] = a.graph.row_map(loc.first * n + r + d);
              for (size_t j = 0, bucket = loc.index * plan.width; j < length; j += n, ++bucket) {
                const size_t first = plan.offsets(bucket);
                const size_t end = plan.offsets(bucket + 1);
                if constexpr (BlockSize == 1) {
                  auto term = [&](size_t k) {
                    size_t address;
                    if constexpr (Direct)
                      address = base[0] + plan.direct(k);
                    else
                      address = a.graph.row_map(loc.first + plan.nodes(k)) + plan.entries(k);
                    auto value = a.values(address);
                    value *= plan.weights(k);
                    return value;
                  };
                  value_type s0 = zero, s1 = zero, s2 = zero, s3 = zero;
                  size_t k = first;
                  for (; k + 3 < end; k += 4) {
                    s0 += term(k);
                    s1 += term(k + 1);
                    s2 += term(k + 2);
                    s3 += term(k + 3);
                  }
                  value_type sum = (s0 + s1) + (s2 + s3);
                  for (; k < end; ++k)
                    sum += term(k);
                  ac.values(begin + j) = sum;
                } else {
                  for (LO c = 0; c < n; c += tile) {
                    const LO nc = std::min(tile, LO(n - c));
                    value_type sum[tile][tile];
                    for (LO d = 0; d < nr; ++d)
                      for (LO e = 0; e < nc; ++e)
                        sum[d][e] = zero;
                    for (size_t k = first; k < end; ++k) {
                      const auto weight = plan.weights(k);
                      size_t offset, row = 0;
                      if constexpr (Direct)
                        offset = plan.direct(k);
                      else {
                        row = (loc.first + plan.nodes(k)) * n + r;
                        offset = plan.entries(k);
                      }
                      for (LO d = 0; d < nr; ++d) {
                        const size_t address = (Direct ? base[d] : a.graph.row_map(row + d)) + offset + c;
                        for (LO e = 0; e < nc; ++e) {
                          auto value = a.values(address + e);
                          value *= weight;
                          sum[d][e] += value;
                        }
                      }
                    }
                    for (LO d = 0; d < nr; ++d)
                      for (LO e = 0; e < nc; ++e)
                        ac.values(begin + (r + d) * length + j + c + e) = sum[d][e];
                  }
                }
              }
            }
          };
          if (loc.interior)
            compute(std::true_type{});
          else
            compute(std::false_type{});
        });
  }

  template <class LocalMatrix>
  static void runNodalProductGPU(const execution_space& exec, size_t numNodes,
                              const LocalMatrix& a, const LocalMatrix& ac, const NumericPlan& plan) {
    using policy = Kokkos::TeamPolicy<execution_space>;
    using value_type = typename decltype(a.values)::non_const_value_type;
    const LO dofs = plan.dofs;
    Kokkos::parallel_for(
        "StructuredRAP: nodal P^T A P", policy(exec, numNodes, Kokkos::AUTO),
        KOKKOS_LAMBDA(const typename policy::member_type& team) {
          const LO node = team.league_rank();
          const auto loc = plan.template locate<true>(node);
          const size_t begin = ac.graph.row_map(node * dofs);
          const size_t length = ac.graph.row_map(node * dofs + 1) - begin;
          // One writer per scalar entry, sharing the plan across all DOF pairs.
          Kokkos::parallel_for(Kokkos::TeamThreadRange(team, length * dofs), [&](const size_t j) {
            const LO rowDof = j / length;
            const LO colDof = j % dofs;
            const size_t bucket = loc.index * plan.width + (j % length) / dofs;
            const size_t base = a.graph.row_map(loc.first * dofs + rowDof);
            value_type sum = KokkosKernels::ArithTraits<value_type>::zero();
            for (size_t k = plan.offsets(bucket); k < plan.offsets(bucket + 1); ++k) {
              const size_t address = loc.interior
                  ? base + plan.direct(k)
                  : a.graph.row_map((loc.first + plan.nodes(k)) * dofs + rowDof) + plan.entries(k);
              auto value = a.values(address + colDof);
              value *= plan.weights(k);
              sum += value;
            }
            ac.values(begin + j) = sum;
          });
        });
  }

  // Traverse each component row separately so sparse blocks and unequal row
  // lengths need no per-entry search for the owning component.
  template <class LocalMatrix>
  static void runConstantCPU(const execution_space& exec, size_t numNodes,
                             const LocalMatrix& a, const LocalMatrix& ac, const NumericPlan& plan) {
    using value_type = typename decltype(a.values)::non_const_value_type;
    const auto zero = KokkosKernels::ArithTraits<value_type>::zero();
    const size_t dofs = plan.dofs;
    Kokkos::parallel_for(
        "StructuredRAP: structured interpolation P^T A P", Kokkos::RangePolicy<execution_space>(exec, 0, numNodes),
        [=](LO node) {
          const auto loc = plan.template locate<false>(node);
          auto compute = [&](auto direct) {
            for (size_t d = 0; d < dofs; ++d) {
              const size_t row = node * dofs + d;
              const size_t base = a.graph.row_map(loc.first * dofs + d);
              auto value = [&](size_t k) {
                if constexpr (decltype(direct)::value)
                  return a.values(base + plan.direct(k));
                else
                  return a.values(a.graph.row_map((loc.first + plan.nodes(k)) * dofs + d) + plan.entries(k));
              };
              size_t bucket = (loc.index * dofs + d) * plan.width;
              const size_t last = ac.graph.row_map(row + 1);
              for (size_t j = ac.graph.row_map(row); j < last; ++j, ++bucket) {
                size_t k = plan.offsets(bucket);
                const size_t end = plan.offsets(bucket + 1);
                value_type s0 = zero, s1 = zero, s2 = zero, s3 = zero;
                for (; k + 3 < end; k += 4) {
                  s0 += value(k);
                  s1 += value(k + 1);
                  s2 += value(k + 2);
                  s3 += value(k + 3);
                }
                value_type sum = (s0 + s1) + (s2 + s3);
                for (; k < end; ++k)
                  sum += value(k);
                ac.values(j) = sum;
              }
            }
          };
          if (loc.interior)
            compute(std::true_type{});
          else
            compute(std::false_type{});
        });
  }

  template <bool Direct, class LocalMatrix>
  static void runConstantPass(const execution_space& exec, size_t numNodes,
                              const LocalMatrix& a, const LocalMatrix& ac, const NumericPlan& plan) {
    using policy = Kokkos::TeamPolicy<execution_space>;
    using value_type = typename decltype(a.values)::non_const_value_type;
    const auto zero = KokkosKernels::ArithTraits<value_type>::zero();
    const size_t dofs = plan.dofs;
    Kokkos::parallel_for(
        "StructuredRAP: structured interpolation P^T A P", policy(exec, numNodes, Kokkos::AUTO),
        KOKKOS_LAMBDA(const typename policy::member_type& team) {
          const LO node = team.league_rank();
          const auto loc = plan.template locate<false>(node);
          if (loc.interior != Direct)
            return;
          const size_t firstRow = node * dofs;
          const auto& rows = ac.graph.row_map;
          // Distribute all entries of the node, including unequal component rows.
          const auto range = Kokkos::TeamThreadRange(team, rows(firstRow), rows(firstRow + dofs));
          Kokkos::parallel_for(range, [&](const size_t j) {
            size_t row = firstRow;
            while (j >= rows(row + 1))
              ++row;
            const size_t d = row - firstRow;
            const size_t base = a.graph.row_map(loc.first * dofs + d);
            auto value = [&](size_t k) {
              if constexpr (Direct)
                return a.values(base + plan.direct(k));
              else
                return a.values(a.graph.row_map((loc.first + plan.nodes(k)) * dofs + d) + plan.entries(k));
            };
            const size_t bucket = (loc.index * dofs + d) * plan.width + (j - rows(row));
            size_t k = plan.offsets(bucket);
            const size_t end = plan.offsets(bucket + 1);
            value_type sum0 = zero, sum1 = zero, sum2 = zero, sum3 = zero;
            for (; k + 3 < end; k += 4) {
              sum0 += value(k);
              sum1 += value(k + 1);
              sum2 += value(k + 2);
              sum3 += value(k + 3);
            }
            value_type sum = (sum0 + sum1) + (sum2 + sum3);
            for (; k < end; ++k)
              sum += value(k);
            ac.values(j) = sum;
          });
        });
  }

  template <class FineStencil>
  static void Compute(const Matrix& A,
                      const Matrix& P,
                      Matrix& Ac,
                      const FineStencil& fineStencil,
                      const int interpolationOrder,
                      const Teuchos::Array<LocalOrdinal>& lFineNodesPerDim,
                      const Teuchos::Array<LocalOrdinal>& lCoarseNodesPerDim,
                      const Teuchos::Array<int>& structuredCoarseningRate,
                      const Teuchos::RCP<Teuchos::ParameterList>& params = Teuchos::null,
                      const bool denseCoarseGraph = false) {
    const std::string timerPrefix = "MueLu: StructuredRAPKernel: ";
    const int dims = fineStencil.numDimensions;
    const LO dofs = fineStencil.dofsPerNode;
    TEUCHOS_TEST_FOR_EXCEPTION(dims < 1 || dims > 3 || dofs <= 0 ||
                               (interpolationOrder != 0 && interpolationOrder != 1) ||
                               A.GetFixedBlockSize() != dofs || fineStencil.stencilOffsets.empty(),
                               std::runtime_error, "Invalid structured RAP stencil or interpolation order.");

    xyz fine{{1, 1, 1}}, coarse{{1, 1, 1}}, rate{{1, 1, 1}};
    size_t numFine = 1, numCoarse = 1;
    for (int d = 0; d < dims; ++d) {
      fine[d] = lFineNodesPerDim[d];
      coarse[d] = lCoarseNodesPerDim[d];
      rate[d] = structuredCoarseningRate[structuredCoarseningRate.size() == 1 ? 0 : d];
      TEUCHOS_TEST_FOR_EXCEPTION(rate[d] <= 0 || fine[d] <= 0 ||
                                 coarse[d] != (fine[d] == 1 ? 1 : (fine[d] - 2) / rate[d] + 2),
                                 std::runtime_error, "Inconsistent structured RAP grid dimensions.");
      numFine *= fine[d];
      numCoarse *= coarse[d];
    }
    TEUCHOS_TEST_FOR_EXCEPTION(A.getRowMap()->getLocalNumElements() != numFine * dofs ||
                               Ac.getRowMap()->getLocalNumElements() != numCoarse * dofs,
                               std::runtime_error, "Structured RAP row counts do not match the grid.");

    execution_space exec;
    const auto a = A.getLocalMatrixDevice();
    const auto ac = Ac.getLocalMatrixDevice();
    const auto comm = A.getRowMap()->getComm();
    const bool linear = interpolationOrder == 1;
    // Ranks must agree on reuse and validation before the collective import.
    auto allRanks = [&](int local) {
      int result = local;
      if (comm->getSize() > 1)
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &local, &result);
      return result != 0;
    };

    using PlanPtr = Teuchos::RCP<NumericPlan>;
    const std::string key = "StructuredRAP numeric plan";
    PlanPtr plan;
    if (!params.is_null() && params->isType<PlanPtr>(key))
      plan = params->get<PlanPtr>(key);
    const bool reuse = !plan.is_null() && plan->order == interpolationOrder &&
        plan->dims == dims && plan->dofs == dofs && plan->fine == fine &&
        plan->coarse == coarse && plan->rate == rate &&
        plan->aNnz == a.nnz() && plan->acNnz == ac.nnz() &&
        plan->aRows == a.graph.row_map.data() && plan->aColumns == a.graph.entries.data() &&
        plan->acRows == ac.graph.row_map.data() && plan->acColumns == ac.graph.entries.data();
    if (!allRanks(reuse)) {
      Teuchos::TimeMonitor timer(*Teuchos::TimeMonitor::getNewTimer(timerPrefix + "prepare numeric entry plan"));
      if (linear) {
        using Layout = typename FineStencil::BlockLayout;
        const bool valid = fineStencil.blockLayout != Layout::Sparse &&
            ((fineStencil.blockLayout == Layout::Dense && !Behavior::debug()) ||
             hasDenseBlocks(exec, a.graph, dofs)) &&
            ((denseCoarseGraph && !Behavior::debug()) || hasDenseBlocks(exec, ac.graph, dofs));
        TEUCHOS_TEST_FOR_EXCEPTION(!allRanks(valid), std::runtime_error,
                                   "Structured linear RAP requires contiguous dense nodal blocks.");
      }

      plan = Teuchos::rcp(new NumericPlan);
      plan->fine = fine;
      plan->coarse = coarse;
      plan->rate = rate;
      plan->dims = dims;
      plan->order = interpolationOrder;
      plan->dofs = dofs;
      plan->width = Ac.getLocalMaxNumRowEntries() / (linear ? dofs : 1);
      plan->aNnz = a.nnz();
      plan->acNnz = ac.nnz();
      plan->aRows = a.graph.row_map.data();
      plan->aColumns = a.graph.entries.data();
      plan->acRows = ac.graph.row_map.data();
      plan->acColumns = ac.graph.entries.data();
      const auto representatives = buildRepresentatives(fineStencil, *plan);
      const bool mapped = comm->getSize() > 1 || !A.getRowMap()->isSameAs(*A.getColMap()) ||
                          !Ac.getRowMap()->isSameAs(*Ac.getColMap());
      Teuchos::RCP<const Matrix> ghostP = Teuchos::rcpFromRef(P);
      Teuchos::RCP<const Map> ghostRows = P.getRowMap();
      Teuchos::RCP<GIDVector> importedIDs;
      GIDView coarseIDs;
      if (mapped) {
        Teuchos::RCP<const Import> remote;
        {
          Teuchos::TimeMonitor select(*Teuchos::TimeMonitor::getNewTimer(timerPrefix + "select importer"));
          Teuchos::RCP<const Import> importer;
          if (A.hasCrsGraph())
            importer = A.getCrsGraph()->getImporter();
          // Map comparisons can be collective. Agree on availability first.
          if (!allRanks(!importer.is_null()) ||
              !importer->getSourceMap()->isSameAs(*P.getRowMap()) ||
              !importer->getTargetMap()->isSameAs(*A.getColMap()))
            importer = Xpetra::ImportFactory<LO, GlobalOrdinal, Node>::Build(P.getRowMap(), A.getColMap());
          const size_t covered = importer->getNumSameIDs() + importer->getNumPermuteIDs() +
                                 importer->getNumRemoteIDs();
          TEUCHOS_TEST_FOR_EXCEPTION(!allRanks(covered == A.getColMap()->getLocalNumElements()),
                                     std::runtime_error, "Structured RAP requires a P row for every A column.");
          // Ranks without receives may still need to export rows.
          if (!allRanks(importer->getNumRemoteIDs() == 0)) {
            remote = remoteImport(*importer);
            ghostRows = remote->getTargetMap();
          }
        }
        if (!remote.is_null()) {
          // With exactly one entry per row, the fine row is also the CRS entry index.
          if (!linear && allRanks(P.getLocalMaxNumRowEntries() <= 1 &&
                                  P.getLocalNumEntries() == P.getRowMap()->getLocalNumElements())) {
            Teuchos::TimeMonitor exchange(*Teuchos::TimeMonitor::getNewTimer(timerPrefix + "import coarse IDs"));
            importedIDs = importCoarseIDs(exec, P, *remote);
            coarseIDs = importedIDs->getLocalViewDevice(Tpetra::Access::ReadOnly);
          } else {
            Teuchos::TimeMonitor exchange(*Teuchos::TimeMonitor::getNewTimer(timerPrefix + "import ghost P rows"));
            ghostP = Xpetra::MatrixFactory<Scalar, LO, GlobalOrdinal, Node>::Build(
                Teuchos::rcpFromRef(P), *remote, P.getDomainMap(), ghostRows);
          }
        }
      }
      if (linear)
        buildPlan<true>(exec, a.graph, ac.graph, P, Ac, mapped, *A.getColMap(),
                        *ghostP, *ghostRows, representatives, *plan);
      else
        buildPlan<false>(exec, a.graph, ac.graph, P, Ac, mapped, *A.getColMap(),
                         *ghostP, *ghostRows, representatives, *plan, coarseIDs);
      exec.fence("StructuredRAP: numeric entry plan prepared");
      if (!params.is_null())
        params->set(key, plan);
    }

    {
      Teuchos::TimeMonitor timer(*Teuchos::TimeMonitor::getNewTimer(timerPrefix + "numeric (structured interpolation)"));
      if (linear) {
        if constexpr (Node::is_gpu) {
          runNodalProductGPU(exec, numCoarse, a, ac, *plan);
        } else {
          switch (dofs) {
            case 1: runNodalProductCPU<1>(exec, numCoarse, a, ac, *plan); break;
            case 2: runNodalProductCPU<2>(exec, numCoarse, a, ac, *plan); break;
            case 3: runNodalProductCPU<3>(exec, numCoarse, a, ac, *plan); break;
            default: runNodalProductCPU<0>(exec, numCoarse, a, ac, *plan); break;
          }
        }
      } else if constexpr (Node::is_gpu) {
        runConstantPass<true>(exec, numCoarse, a, ac, *plan);
        runConstantPass<false>(exec, numCoarse, a, ac, *plan);
      } else {
        runConstantCPU(exec, numCoarse, a, ac, *plan);
      }
      exec.fence("StructuredRAP: structured product complete");
    }

    if (!Ac.isFillComplete()) {
      Teuchos::TimeMonitor timer(*Teuchos::TimeMonitor::getNewTimer(timerPrefix + "fillComplete"));
      Ac.fillComplete(P.getDomainMap(), P.getDomainMap(), params);
    }
  }
};

}  // namespace Details
}  // namespace MueLu

#endif  // MUELU_STRUCTUREDRAPKERNEL_HPP
