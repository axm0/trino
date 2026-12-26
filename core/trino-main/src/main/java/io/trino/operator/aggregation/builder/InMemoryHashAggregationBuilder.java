/*
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package io.trino.operator.aggregation.builder;

import com.google.common.annotations.VisibleForTesting;
import com.google.common.collect.ImmutableList;
import com.google.common.collect.Iterables;
import com.google.common.primitives.Ints;
import com.google.common.util.concurrent.ListenableFuture;
import io.airlift.units.DataSize;
import io.trino.array.IntBigArray;
import io.trino.memory.context.LocalMemoryContext;
import io.trino.operator.AggregationMetrics;
import io.trino.operator.FlatHashStrategyCompiler;
import io.trino.operator.GroupByHash;
import io.trino.operator.MeasuredGroupByHashWork;
import io.trino.operator.OperatorContext;
import io.trino.operator.TransformWork;
import io.trino.operator.UpdateMemory;
import io.trino.operator.Work;
import io.trino.operator.WorkProcessor;
import io.trino.operator.WorkProcessor.ProcessState;
import io.trino.operator.aggregation.AccumulatorFactory.RawInputFunction;
import io.trino.operator.aggregation.AggregatorFactory;
import io.trino.operator.aggregation.GroupedAggregator;
import io.trino.operator.aggregation.GroupedAggregator.PageInput;
import io.trino.operator.aggregation.builder.FusedAggregationCompiler.Member;
import io.trino.operator.aggregation.state.FlatAggregationStateLayout;
import io.trino.operator.aggregation.state.FlatAggregationStateLayout.StatePlacement;
import io.trino.operator.aggregation.state.FlatStateFactory;
import io.trino.operator.aggregation.state.FlatStateRows;
import io.trino.spi.Page;
import io.trino.spi.PageBuilder;
import io.trino.spi.block.BlockBuilder;
import io.trino.spi.function.GroupedAccumulatorState;
import io.trino.spi.type.Type;
import io.trino.sql.planner.plan.AggregationNode.Step;
import it.unimi.dsi.fastutil.ints.AbstractIntIterator;
import it.unimi.dsi.fastutil.ints.IntIterator;

import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.Optional;
import java.util.OptionalLong;
import java.util.stream.IntStream;

import static com.google.common.collect.ImmutableList.toImmutableList;
import static com.google.common.collect.Iterators.limit;
import static io.trino.SystemSessionProperties.isFlatAggregationStateEnabled;
import static io.trino.SystemSessionProperties.isFusedAggregationUpdateEnabled;
import static io.trino.operator.GroupByHash.createGroupByHash;
import static io.trino.spi.block.PageBuilderStatus.DEFAULT_MAX_PAGE_SIZE_IN_BYTES;
import static io.trino.spi.type.BigintType.BIGINT;
import static java.lang.Math.clamp;
import static java.lang.Math.max;
import static java.lang.Math.min;
import static java.util.Collections.nCopies;
import static java.util.Objects.requireNonNull;

public class InMemoryHashAggregationBuilder
        implements HashAggregationBuilder
{
    // flat state rows up to this size still fit in L2 on Graviton and current x86
    @VisibleForTesting
    public static final long MAX_CACHED_STATE_ROWS_BYTES = 1024 * 1024;
    // shorter strips spend more on calls per aggregation, longer ones push wide rows out of cache
    @VisibleForTesting
    public static final int STATE_ROWS_STRIP_POSITIONS = 512;
    // most groups written to a page at a time
    private static final int MAX_OUTPUT_RANGE_GROUPS = 256;
    // most variable width keys written to a page before checking whether it is full
    private static final int MAX_VARIABLE_WIDTH_KEYS = 16;

    private final int[] groupByChannels;
    private final GroupByHash groupByHash;
    private final List<Type> groupByOutputTypes;
    private final List<GroupedAggregator> groupedAggregators;
    // shared by the aggregators whose states it holds, so it is accounted here once
    private final Optional<FlatStateRows> stateRows;
    private final List<GroupedAggregator> flatStateAggregators;
    // the index of each flat state aggregator in the aggregators
    private final List<Integer> flatStateAggregatorIndexes;
    // adds the input of flat state aggregations in generated loops, for pages added while the flat state rows fit in cache
    private final Optional<FusedAggregationUpdate> fusedUpdate;
    private final List<GroupedAggregator> perFieldStateAggregators;
    private final boolean partial;
    private final OptionalLong maxPartialMemory;
    private final UpdateMemory updateMemory;
    private final LocalMemoryContext compactionMemory;
    private final AggregationMetrics aggregationMetrics;

    private boolean full;
    private long fusedPageCount;

    public InMemoryHashAggregationBuilder(
            List<AggregatorFactory> aggregatorFactories,
            Step step,
            int expectedGroups,
            List<Type> groupByTypes,
            List<Integer> groupByChannels,
            boolean spillable,
            OperatorContext operatorContext,
            Optional<DataSize> maxPartialMemory,
            FlatHashStrategyCompiler hashStrategyCompiler,
            FusedAggregationCompiler fusedAggregationCompiler,
            UpdateMemory updateMemory,
            AggregationMetrics aggregationMetrics)
    {
        this(aggregatorFactories,
                step,
                expectedGroups,
                groupByTypes,
                groupByChannels,
                spillable,
                operatorContext,
                maxPartialMemory,
                Optional.empty(),
                hashStrategyCompiler,
                fusedAggregationCompiler,
                updateMemory,
                aggregationMetrics);
    }

    public InMemoryHashAggregationBuilder(
            List<AggregatorFactory> aggregatorFactories,
            Step step,
            int expectedGroups,
            List<Type> groupByTypes,
            List<Integer> groupByChannels,
            boolean spillable,
            OperatorContext operatorContext,
            Optional<DataSize> maxPartialMemory,
            Optional<Integer> unspillIntermediateChannelOffset,
            FlatHashStrategyCompiler hashStrategyCompiler,
            FusedAggregationCompiler fusedAggregationCompiler,
            UpdateMemory updateMemory,
            AggregationMetrics aggregationMetrics)
    {
        this.groupByOutputTypes = ImmutableList.copyOf(groupByTypes);
        this.groupByChannels = Ints.toArray(groupByChannels);

        this.groupByHash = createGroupByHash(
                operatorContext.getSession(),
                groupByTypes,
                spillable,
                expectedGroups,
                hashStrategyCompiler,
                updateMemory);
        this.partial = step.isOutputPartial();
        this.maxPartialMemory = maxPartialMemory.map(dataSize -> OptionalLong.of(dataSize.toBytes())).orElseGet(OptionalLong::empty);
        this.updateMemory = requireNonNull(updateMemory, "updateMemory is null");

        // wrapper each function with an aggregator
        requireNonNull(aggregatorFactories, "aggregatorFactories is null");
        // raw input only: unspilled and intermediate input is combined, which the update does not fuse
        boolean fuseUpdates = step.isInputRaw() && unspillIntermediateChannelOffset.isEmpty() && isFusedAggregationUpdateEnabled(operatorContext.getSession());
        FlatStates flatStates = createFlatStates(aggregatorFactories, isFlatAggregationStateEnabled(operatorContext.getSession()), fuseUpdates);
        this.stateRows = flatStates.rows();
        ImmutableList.Builder<GroupedAggregator> builder = ImmutableList.builderWithExpectedSize(aggregatorFactories.size());
        ImmutableList.Builder<GroupedAggregator> flatStateAggregators = ImmutableList.builder();
        ImmutableList.Builder<Integer> flatStateAggregatorIndexes = ImmutableList.builder();
        ImmutableList.Builder<GroupedAggregator> perFieldStateAggregators = ImmutableList.builder();
        for (int i = 0; i < aggregatorFactories.size(); i++) {
            AggregatorFactory accumulatorFactory = aggregatorFactories.get(i);
            Optional<List<GroupedAccumulatorState>> states = flatStates.states().get(i);
            GroupedAggregator aggregator;
            if (unspillIntermediateChannelOffset.isPresent()) {
                aggregator = accumulatorFactory.createUnspillGroupedAggregator(step, unspillIntermediateChannelOffset.get() + i, aggregationMetrics, states);
            }
            else {
                aggregator = accumulatorFactory.createGroupedAggregator(aggregationMetrics, states);
            }
            builder.add(aggregator);
            if (states.isPresent()) {
                flatStateAggregators.add(aggregator);
                flatStateAggregatorIndexes.add(i);
            }
            else {
                perFieldStateAggregators.add(aggregator);
            }
        }
        groupedAggregators = builder.build();
        this.flatStateAggregators = flatStateAggregators.build();
        this.flatStateAggregatorIndexes = flatStateAggregatorIndexes.build();
        this.perFieldStateAggregators = perFieldStateAggregators.build();

        if (fuseUpdates) {
            this.fusedUpdate = createFusedUpdate(fusedAggregationCompiler, aggregatorFactories, flatStates, this.flatStateAggregatorIndexes);
        }
        else {
            this.fusedUpdate = Optional.empty();
        }
        this.aggregationMetrics = requireNonNull(aggregationMetrics, "aggregationMetrics is null");
        compactionMemory = operatorContext.newLocalUserMemoryContext(InMemoryHashAggregationBuilder.class.getSimpleName());
    }

    /**
     * Places the states of every aggregation whose states are all fixed-width in one flat row per
     * group, if they {@link #shouldUseFlatState should use flat state}.
     */
    private static FlatStates createFlatStates(List<AggregatorFactory> aggregatorFactories, boolean flatAggregationStateEnabled, boolean fuseUpdates)
    {
        FlatStates perField = new FlatStates(Optional.empty(), nCopies(aggregatorFactories.size(), Optional.empty()), nCopies(aggregatorFactories.size(), Optional.empty()));
        if (!flatAggregationStateEnabled) {
            return perField;
        }

        List<Optional<List<FlatStateFactory<?>>>> flatStateFactories = aggregatorFactories.stream()
                .map(AggregatorFactory::getFlatStateFactories)
                .collect(toImmutableList());
        if (!shouldUseFlatState(aggregatorFactories, flatStateFactories, fuseUpdates)) {
            return perField;
        }
        Optional<FlatAggregationStateLayout> optionalLayout = FlatAggregationStateLayout.create(flatStateFactories.stream()
                .flatMap(Optional::stream)
                .flatMap(List::stream)
                .collect(toImmutableList()));
        if (optionalLayout.isEmpty()) {
            return perField;
        }
        FlatAggregationStateLayout layout = optionalLayout.get();

        FlatStateRows rows = layout.createRows();
        Iterator<GroupedAccumulatorState> flatStates = layout.createStates(rows).iterator();
        Iterator<StatePlacement> flatPlacements = layout.placements().iterator();
        ImmutableList.Builder<Optional<List<GroupedAccumulatorState>>> states = ImmutableList.builderWithExpectedSize(aggregatorFactories.size());
        ImmutableList.Builder<Optional<List<StatePlacement>>> placements = ImmutableList.builderWithExpectedSize(aggregatorFactories.size());
        for (Optional<List<FlatStateFactory<?>>> factories : flatStateFactories) {
            if (factories.isEmpty()) {
                states.add(Optional.empty());
                placements.add(Optional.empty());
            }
            else {
                states.add(Optional.of(ImmutableList.copyOf(limit(flatStates, factories.get().size()))));
                placements.add(Optional.of(ImmutableList.copyOf(limit(flatPlacements, factories.get().size()))));
            }
        }
        return new FlatStates(Optional.of(rows), states.build(), placements.build());
    }

    /**
     * Returns whether to keep the states of the aggregations that have flat state factories in flat rows. Several
     * aggregations gain from sharing a row. A single one uses flat rows only where the generated loop of the fused update
     * reads and writes more than one field of its states at constant offsets from the row. Otherwise it keeps its own
     * state, as a count or a max does, and any single aggregation when the update is not fused.
     */
    private static boolean shouldUseFlatState(List<AggregatorFactory> aggregatorFactories, List<Optional<List<FlatStateFactory<?>>>> flatStateFactories, boolean fuseUpdates)
    {
        long flatAggregationCount = flatStateFactories.stream().filter(Optional::isPresent).count();
        if (flatAggregationCount != 1) {
            return flatAggregationCount > 1;
        }
        if (!fuseUpdates) {
            return false;
        }
        int index = Iterables.indexOf(flatStateFactories, Optional::isPresent);
        List<FlatStateFactory<?>> stateFactories = flatStateFactories.get(index).orElseThrow();
        return isFusable(aggregatorFactories.get(index), stateFactories)
                && stateFactories.stream().mapToInt(FlatStateFactory::fieldCount).sum() > 1;
    }

    /**
     * Returns whether generated loops can add the raw input of an aggregation over flat states: its input function adds
     * input without the accumulator, and its states have views. {@code InOut} states, such as those of min and max, have
     * no views.
     */
    private static boolean isFusable(AggregatorFactory aggregatorFactory, List<FlatStateFactory<?>> stateFactories)
    {
        return aggregatorFactory.getRawInputFunction().isPresent()
                && stateFactories.stream().allMatch(FlatStateFactory::hasViews);
    }

    /**
     * Returns the update that adds the raw input of the {@link #isFusable fusable} aggregations over
     * flat states, or empty if there are none or its loops cannot be generated. Fusing pays off by
     * updating several aggregations of a row together, and by updating the fields of a state at
     * constant offsets, which also helps an aggregation on its own. The other aggregations add their
     * input on their own.
     */
    private static Optional<FusedAggregationUpdate> createFusedUpdate(
            FusedAggregationCompiler compiler,
            List<AggregatorFactory> aggregatorFactories,
            FlatStates flatStates,
            List<Integer> flatStateAggregatorIndexes)
    {
        // the members, as indexes of the page inputs the update fuses
        ImmutableList.Builder<Integer> memberIndexes = ImmutableList.builder();
        ImmutableList.Builder<List<GroupedAccumulatorState>> owners = ImmutableList.builder();
        ImmutableList.Builder<Member> members = ImmutableList.builder();
        for (int input = 0; input < flatStateAggregatorIndexes.size(); input++) {
            int index = flatStateAggregatorIndexes.get(input);
            AggregatorFactory aggregatorFactory = aggregatorFactories.get(index);
            if (isFusable(aggregatorFactory, aggregatorFactory.getFlatStateFactories().orElseThrow())) {
                RawInputFunction inputFunction = aggregatorFactory.getRawInputFunction().orElseThrow();
                memberIndexes.add(input);
                owners.add(flatStates.states().get(index).orElseThrow());
                members.add(new Member(inputFunction.aggregation(), inputFunction.function(), flatStates.placements().get(index).orElseThrow()));
            }
        }
        List<Integer> fusable = memberIndexes.build();
        if (fusable.isEmpty()) {
            return Optional.empty();
        }
        FlatStateRows rows = flatStates.rows().orElseThrow();
        return compiler.compile(rows.rowSize(), members.build())
                .map(update -> new FusedAggregationUpdate(update, rows, flatStateAggregatorIndexes.size(), fusable, owners.build()));
    }

    @Override
    public void close()
    {
        compactionMemory.close();
    }

    @Override
    public Work<?> processPage(Page page)
    {
        if (groupedAggregators.isEmpty()) {
            return new MeasuredGroupByHashWork<>(groupByHash.addPage(page.getColumns(groupByChannels)), aggregationMetrics);
        }

        // The previous page's state is still charged while each aggregation reserves its temporary space.
        for (GroupedAggregator aggregator : groupedAggregators) {
            aggregator.compactIfNecessary(compactionMemory);
        }

        return new TransformWork<>(
                new MeasuredGroupByHashWork<>(groupByHash.getGroupIds(page.getColumns(groupByChannels)), aggregationMetrics),
                groupByIdBlock -> {
                    int groupCount = groupByHash.getGroupCount();
                    for (GroupedAggregator groupedAggregator : perFieldStateAggregators) {
                        groupedAggregator.processPage(groupCount, groupByIdBlock, page);
                    }
                    processFlatStatePage(groupCount, groupByIdBlock, page);
                    // we do not need any output from TransformWork for this case
                    return null;
                });
    }

    /**
     * Updates the flat state rows strip by strip: every aggregation adds a strip of positions before
     * any moves on to the next, so the rows of the strip's groups are still in cache for each of them.
     * While the rows fit in cache, the page is one strip, and the fused update, if it takes the page,
     * adds it for its aggregations together. For ten mixed aggregations over 4,000 groups, fused
     * updates took about 0.75 of the time of separate updates while the rows fit in cache, and were
     * slower than strips once the rows outgrew it.
     */
    private void processFlatStatePage(int groupCount, int[] groupIds, Page page)
    {
        if (flatStateAggregators.isEmpty()) {
            return;
        }
        PageInput[] inputs = new PageInput[flatStateAggregators.size()];
        for (int i = 0; i < inputs.length; i++) {
            inputs[i] = flatStateAggregators.get(i).prepareInput(groupCount, page);
        }
        int positionCount = page.getPositionCount();
        // Strips pay off only once the rows no longer fit in cache, and fused updates only while
        // they do. The rows already include this page's new groups, since preparing the inputs grew them.
        int stripPositions = positionCount;
        if (stateRows.orElseThrow().getRetainedSizeInBytes() > MAX_CACHED_STATE_ROWS_BYTES) {
            stripPositions = STATE_ROWS_STRIP_POSITIONS;
        }
        else if (fusedUpdate.isPresent()) {
            Optional<PageInput[]> fusedInputs = fusedUpdate.get().fuse(inputs, positionCount);
            if (fusedInputs.isPresent()) {
                inputs = fusedInputs.get();
                fusedPageCount++;
            }
        }
        long start = System.nanoTime();
        for (int fromPosition = 0; fromPosition < positionCount; fromPosition += stripPositions) {
            int toPosition = min(fromPosition + stripPositions, positionCount);
            for (PageInput input : inputs) {
                input.addPositions(groupIds, fromPosition, toPosition);
            }
        }
        aggregationMetrics.recordAccumulatorUpdateTimeSince(start);
    }

    @Override
    public void updateMemory()
    {
        updateMemory.update();
    }

    @Override
    public boolean isFull()
    {
        return full;
    }

    @Override
    public ListenableFuture<Void> startMemoryRevoke()
    {
        throw new UnsupportedOperationException("startMemoryRevoke not supported for InMemoryHashAggregationBuilder");
    }

    @Override
    public void finishMemoryRevoke()
    {
        throw new UnsupportedOperationException("finishMemoryRevoke not supported for InMemoryHashAggregationBuilder");
    }

    public long getSizeInMemory()
    {
        long sizeInMemory = groupByHash.getEstimatedSize();
        for (GroupedAggregator groupedAggregator : groupedAggregators) {
            sizeInMemory += groupedAggregator.getEstimatedSize();
        }
        if (stateRows.isPresent()) {
            sizeInMemory += stateRows.get().getRetainedSizeInBytes();
        }
        if (fusedUpdate.isPresent()) {
            sizeInMemory += fusedUpdate.get().getRetainedSizeInBytes();
        }

        // a flush does not free the dictionary look-back, since the next page with that dictionary rebuilds it
        updateIsFull(sizeInMemory - groupByHash.getDictionaryLookBackSizeInBytes());
        return sizeInMemory;
    }

    private void updateIsFull(long sizeInMemory)
    {
        if (!partial || maxPartialMemory.isEmpty()) {
            return;
        }

        full = sizeInMemory > maxPartialMemory.orElseThrow();
    }

    /**
     * building hash sorted results requires memory for sorting group IDs.
     * This method returns size of that memory requirement.
     */
    public long getGroupIdsSortingSize()
    {
        return getGroupCount() * Integer.BYTES;
    }

    public void setSpillOutput()
    {
        for (GroupedAggregator groupedAggregator : groupedAggregators) {
            groupedAggregator.setSpillOutput();
        }
    }

    public int getKeyChannels()
    {
        return groupByChannels.length;
    }

    public long getGroupCount()
    {
        return groupByHash.getGroupCount();
    }

    @Override
    public WorkProcessor<Page> buildResult()
    {
        groupByHash.startReleasingOutput();
        for (GroupedAggregator groupedAggregator : groupedAggregators) {
            groupedAggregator.prepareFinal(updateMemory);
        }
        // Always update the current memory usage after calling GroupedAggregator#prepareFinal(), since it can increase
        // memory consumption significantly in some situations. This also captures any memory usage reduction the
        // groupByHash may have initiated for releasing output
        updateMemory();
        // Only incrementally release memory while producing output for final aggregations, since partial aggregations
        // have a fixed memory limit and can be expected to fully flush and release their output quickly
        boolean releaseMemoryOnOutput = !partial;
        return WorkProcessor.create(new ConsecutiveGroupsResult(new PageBuilder(buildTypes()), releaseMemoryOnOutput));
    }

    public WorkProcessor<Page> buildSpillResult()
    {
        return buildHashSortedResult(hashSortedGroupIds(), new PageBuilder(buildSpillTypes()));
    }

    public List<Type> buildSpillTypes()
    {
        ArrayList<Type> types = new ArrayList<>(groupByOutputTypes);
        for (GroupedAggregator groupedAggregator : groupedAggregators) {
            types.add(groupedAggregator.getSpillType());
        }
        // raw hash
        types.add(BIGINT);
        return types;
    }

    @VisibleForTesting
    public Optional<FlatStateRows> getStateRows()
    {
        return stateRows;
    }

    /**
     * Returns the aggregations whose raw input the fused update adds, as indexes of the
     * aggregators, one list per batch.
     */
    @VisibleForTesting
    public List<List<Integer>> getFusedBatches()
    {
        return fusedUpdate.map(FusedAggregationUpdate::batches).orElse(ImmutableList.of()).stream()
                .map(batch -> batch.stream()
                        .map(flatStateAggregatorIndexes::get)
                        .collect(toImmutableList()))
                .collect(toImmutableList());
    }

    /**
     * Returns the number of pages the fused update added.
     */
    @VisibleForTesting
    public long getFusedPageCount()
    {
        return fusedPageCount;
    }

    @VisibleForTesting
    public List<GroupedAggregator> getGroupedAggregators()
    {
        return groupedAggregators;
    }

    @VisibleForTesting
    public int getCapacity()
    {
        return groupByHash.getCapacity();
    }

    /**
     * Writes the groups in the order of their ids, a range of groups at a time: the keys of the range, then its results
     * of each aggregation. Keys and results that vary in size, such as strings and arrays, can grow from a few bytes to
     * megabytes within a range, so they are written first and in small steps, and the range ends at the step that fills
     * the page. A step is one group if any result varies in size, and otherwise {@link #MAX_VARIABLE_WIDTH_KEYS} keys.
     * The variable width data of a page exceeds the limit by no more than one step.
     */
    private class ConsecutiveGroupsResult
            implements WorkProcessor.Process<Page>
    {
        private final PageBuilder pageBuilder;
        private final boolean releaseMemoryOnOutput;
        private final int groupCount = groupByHash.getGroupCount();
        private final boolean variableWidthKeys = groupByOutputTypes.stream().anyMatch(Type::isFlatVariableWidth);
        // indexes of the aggregators
        private final int[] variableWidthResults;
        private final int[] fixedWidthResults;

        private int nextGroupId;

        public ConsecutiveGroupsResult(PageBuilder pageBuilder, boolean releaseMemoryOnOutput)
        {
            this.pageBuilder = requireNonNull(pageBuilder, "pageBuilder is null");
            this.releaseMemoryOnOutput = releaseMemoryOnOutput;
            this.variableWidthResults = IntStream.range(0, groupedAggregators.size())
                    .filter(i -> groupedAggregators.get(i).getType().isFlatVariableWidth())
                    .toArray();
            this.fixedWidthResults = IntStream.range(0, groupedAggregators.size())
                    .filter(i -> !groupedAggregators.get(i).getType().isFlatVariableWidth())
                    .toArray();
        }

        @Override
        public ProcessState<Page> process()
        {
            if (nextGroupId == groupCount) {
                return ProcessState.finished();
            }

            pageBuilder.reset();

            while (!pageBuilder.isFull() && nextGroupId < groupCount) {
                int count = appendVariableWidthColumns(min(calculateRangeSize(pageBuilder), groupCount - nextGroupId));
                if (!variableWidthKeys) {
                    groupByHash.appendValuesTo(nextGroupId, count, pageBuilder);
                }
                for (int i : fixedWidthResults) {
                    groupedAggregators.get(i).evaluate(nextGroupId, count, pageBuilder.getBlockBuilder(groupByChannels.length + i));
                }
                pageBuilder.declarePositions(count);
                nextGroupId += count;
            }

            // Update memory usage after producing each page of output
            if (releaseMemoryOnOutput) {
                updateMemory();
            }

            return ProcessState.ofResult(pageBuilder.build());
        }

        /**
         * Writes the keys, if any of them has a variable width, and the variable width results. Returns the number of
         * groups written, which is less than {@code maxCount} if they fill the page.
         */
        private int appendVariableWidthColumns(int maxCount)
        {
            if (!variableWidthKeys && variableWidthResults.length == 0) {
                return maxCount;
            }
            int maxStep = variableWidthResults.length == 0 ? MAX_VARIABLE_WIDTH_KEYS : 1;
            int count = 0;
            while (count < maxCount && !pageBuilder.isFull()) {
                int step = min(maxStep, maxCount - count);
                if (variableWidthKeys) {
                    groupByHash.appendValuesTo(nextGroupId + count, step, pageBuilder);
                }
                for (int i : variableWidthResults) {
                    groupedAggregators.get(i).evaluate(nextGroupId + count, pageBuilder.getBlockBuilder(groupByChannels.length + i));
                }
                count += step;
            }
            return count;
        }
    }

    /**
     * The number of groups to add next to a page that is not full: at most half of what fits if they are as large as the
     * groups already in the page, so that a page of similar groups ends at the group that fills it.
     */
    private static int calculateRangeSize(PageBuilder pageBuilder)
    {
        if (pageBuilder.isEmpty()) {
            return 1;
        }
        long sizeInBytes = pageBuilder.getSizeInBytes();
        long averageGroupBytes = max(1, sizeInBytes / pageBuilder.getPositionCount());
        return clamp((DEFAULT_MAX_PAGE_SIZE_IN_BYTES - sizeInBytes) / 2 / averageGroupBytes, 1, MAX_OUTPUT_RANGE_GROUPS);
    }

    private WorkProcessor<Page> buildHashSortedResult(IntIterator groupIds, PageBuilder pageBuilder)
    {
        BlockBuilder[] aggregationOutputs = new BlockBuilder[groupedAggregators.size()];
        int rawHashIndex = groupByChannels.length + groupedAggregators.size();
        return WorkProcessor.create(() -> {
            if (!groupIds.hasNext()) {
                return ProcessState.finished();
            }

            pageBuilder.reset();
            for (int i = 0; i < aggregationOutputs.length; i++) {
                aggregationOutputs[i] = pageBuilder.getBlockBuilder(groupByChannels.length + i);
            }
            BlockBuilder rawHashOutput = pageBuilder.getBlockBuilder(rawHashIndex);

            while (!pageBuilder.isFull() && groupIds.hasNext()) {
                int groupId = groupIds.nextInt();

                groupByHash.appendValuesTo(groupId, pageBuilder);

                pageBuilder.declarePosition();
                for (int i = 0; i < aggregationOutputs.length; i++) {
                    groupedAggregators.get(i).evaluate(groupId, aggregationOutputs[i]);
                }

                BIGINT.writeLong(rawHashOutput, groupByHash.getRawHash(groupId));
            }

            return ProcessState.ofResult(pageBuilder.build());
        });
    }

    public List<Type> buildTypes()
    {
        ArrayList<Type> types = new ArrayList<>(groupByOutputTypes);
        for (GroupedAggregator groupedAggregator : groupedAggregators) {
            types.add(groupedAggregator.getType());
        }
        return types;
    }

    private IntIterator hashSortedGroupIds()
    {
        IntBigArray groupIds = new IntBigArray();
        groupIds.ensureCapacity(groupByHash.getGroupCount());
        for (int i = 0; i < groupByHash.getGroupCount(); i++) {
            groupIds.set(i, i);
        }

        groupIds.sort(0, groupByHash.getGroupCount(), (leftGroupId, rightGroupId) ->
                Long.compare(groupByHash.getRawHash(leftGroupId), groupByHash.getRawHash(rightGroupId)));

        return new AbstractIntIterator()
        {
            private final int totalPositions = groupByHash.getGroupCount();
            private int position;

            @Override
            public boolean hasNext()
            {
                return position < totalPositions;
            }

            @Override
            public int nextInt()
            {
                return groupIds.get(position++);
            }
        };
    }

    public static List<Type> toTypes(List<? extends Type> groupByType, List<AggregatorFactory> factories)
    {
        ImmutableList.Builder<Type> types = ImmutableList.builderWithExpectedSize(groupByType.size() + factories.size());
        types.addAll(groupByType);
        for (AggregatorFactory factory : factories) {
            types.add(factory.getOutputType());
        }
        return types.build();
    }

    // the flat states of each aggregation, and where they are in the row
    private record FlatStates(Optional<FlatStateRows> rows, List<Optional<List<GroupedAccumulatorState>>> states, List<Optional<List<StatePlacement>>> placements)
    {
        private FlatStates
        {
            requireNonNull(rows, "rows is null");
            states = ImmutableList.copyOf(requireNonNull(states, "states is null"));
            placements = ImmutableList.copyOf(requireNonNull(placements, "placements is null"));
        }
    }
}
