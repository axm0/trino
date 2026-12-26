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
package io.trino.operator;

import com.google.common.annotations.VisibleForTesting;
import io.trino.spi.Page;
import io.trino.spi.PageBuilder;
import io.trino.spi.block.Block;
import io.trino.spi.block.BlockBuilder;
import io.trino.spi.block.DictionaryBlock;
import io.trino.spi.block.RunLengthEncodedBlock;
import io.trino.spi.block.ValueBlock;
import io.trino.spi.type.AbstractLongType;
import io.trino.spi.type.DecimalType;
import io.trino.spi.type.Type;

import java.util.Arrays;

import static com.google.common.base.Preconditions.checkArgument;
import static com.google.common.base.Preconditions.checkState;
import static com.google.common.base.Verify.verify;
import static io.airlift.slice.SizeOf.instanceSize;
import static io.airlift.slice.SizeOf.sizeOfIntArray;
import static io.trino.spi.type.BigintType.BIGINT;
import static io.trino.spi.type.DateType.DATE;
import static io.trino.spi.type.IntegerType.INTEGER;
import static io.trino.spi.type.SmallintType.SMALLINT;
import static io.trino.spi.type.TinyintType.TINYINT;
import static java.lang.Math.max;
import static java.lang.Math.min;
import static java.util.Objects.checkFromIndexSize;
import static java.util.Objects.requireNonNull;

/**
 * Groups by a single integer key held in a Java long: a bigint, integer, smallint, tinyint, date, or short decimal.
 */
public class LongGroupByHash
        implements GroupByHash
{
    private static final int INSTANCE_SIZE = instanceSize(LongGroupByHash.class);
    private static final int BATCH_SIZE = 1024;

    private final Type type;
    private final int expectedSize;
    // The keys and their group ids. This is a dense table until the keys do not fit in a small range, and from then on a hash
    // table with the layout for the width of the type.
    private GroupKeyTable table;

    private DictionaryLookBack dictionaryLookBack;

    // reserve enough memory before rehash
    private final UpdateMemory updateMemory;
    private long preallocatedMemoryInBytes;
    private long currentPageSizeInBytes;

    public LongGroupByHash(Type type, int expectedSize, UpdateMemory updateMemory)
    {
        this.type = requireNonNull(type, "type is null");
        checkArgument(isSupportedType(type), "Unsupported type: %s", type);
        checkArgument(expectedSize > 0, "expectedSize must be greater than zero");
        this.expectedSize = expectedSize;
        table = new DenseKeyTable();

        // This interface is used for actively reserving memory (push model) for rehash.
        // The caller can also query memory usage on this object (pull model)
        this.updateMemory = requireNonNull(updateMemory, "updateMemory is null");
    }

    private LongGroupByHash(LongGroupByHash other)
    {
        type = other.type;
        expectedSize = other.expectedSize;
        table = other.table.copy();
        dictionaryLookBack = other.dictionaryLookBack == null ? null : other.dictionaryLookBack.copy();
        updateMemory = other.updateMemory;
        preallocatedMemoryInBytes = other.preallocatedMemoryInBytes;
        currentPageSizeInBytes = other.currentPageSizeInBytes;
    }

    /**
     * Only types whose values are the same exactly when their longs are equal, and whose hash is {@link AbstractLongType#hash}.
     */
    static boolean isSupportedType(Type type)
    {
        return type.equals(BIGINT) ||
                type.equals(INTEGER) ||
                type.equals(SMALLINT) ||
                type.equals(TINYINT) ||
                type.equals(DATE) ||
                (type instanceof DecimalType decimalType && decimalType.isShort());
    }

    private static boolean is64BitType(Type type)
    {
        return type.equals(BIGINT) || type instanceof DecimalType;
    }

    @Override
    public long getEstimatedSize()
    {
        return INSTANCE_SIZE +
                table.getRetainedSizeInBytes() +
                getDictionaryLookBackSizeInBytes() +
                preallocatedMemoryInBytes;
    }

    @Override
    public long getDictionaryLookBackSizeInBytes()
    {
        return dictionaryLookBack == null ? 0 : dictionaryLookBack.getRetainedSizeInBytes();
    }

    @Override
    public int getGroupCount()
    {
        return table.getGroupCount();
    }

    @Override
    public void startReleasingOutput()
    {
        checkNotReleasingOutput();
        // output reads only the key of each group
        table.releaseSlots();
        dictionaryLookBack = null;
        currentPageSizeInBytes = 0;
        // a rehash refused after the final insert leaves a reservation, and output never grows the hash
        preallocatedMemoryInBytes = 0;
    }

    @Override
    public void appendValuesTo(int startGroupId, int count, PageBuilder pageBuilder)
    {
        GroupKeyTable table = this.table;
        checkFromIndexSize(startGroupId, count, table.getGroupCount());
        BlockBuilder blockBuilder = pageBuilder.getBlockBuilder(0);
        int nullGroupId = table.getNullGroupId();
        int endGroupId = startGroupId + count;
        for (int groupId = startGroupId; groupId < endGroupId; groupId++) {
            if (groupId == nullGroupId) {
                blockBuilder.appendNull();
            }
            else {
                type.writeLong(blockBuilder, getKey(table, groupId));
            }
        }
    }

    @Override
    public Work<?> addPage(Page page)
    {
        checkNotReleasingOutput();
        currentPageSizeInBytes = page.getRetainedSizeInBytes();
        return switch (page.getBlock(0)) {
            case RunLengthEncodedBlock rleBlock -> new AddRunLengthEncodedPageWork(rleBlock);
            case DictionaryBlock dictionaryBlock -> new AddDictionaryPageWork(dictionaryBlock);
            case ValueBlock valueBlock -> new AddPageWork(valueBlock);
        };
    }

    @Override
    public Work<int[]> getGroupIds(Page page)
    {
        checkNotReleasingOutput();
        // the page and the group ids it returns are reserved as part of a growth request
        currentPageSizeInBytes = page.getRetainedSizeInBytes() + sizeOfIntArray(page.getPositionCount());
        return switch (page.getBlock(0)) {
            case RunLengthEncodedBlock rleBlock -> new GetRunLengthEncodedGroupIdsWork(rleBlock);
            case DictionaryBlock dictionaryBlock -> new GetDictionaryGroupIdsWork(dictionaryBlock);
            case ValueBlock valueBlock -> new GetGroupIdsWork(valueBlock);
        };
    }

    @Override
    public long getRawHash(int groupId)
    {
        // every supported type has this hash code operator, and the null group has the value 0, which hashes to 0 as null does
        return AbstractLongType.hash(getKey(table, groupId));
    }

    @VisibleForTesting
    @Override
    public int getCapacity()
    {
        return table.getCapacity();
    }

    @Override
    public GroupByHash copy()
    {
        return new LongGroupByHash(this);
    }

    private void checkNotReleasingOutput()
    {
        checkState(!table.isReleased(), "already releasing output");
    }

    // The next two methods run for each row or group. They choose the class of the table themselves, because in a server that has
    // used all three classes, a virtual call would not be inlined.
    private static long getKey(GroupKeyTable table, int groupId)
    {
        return switch (table) {
            case DenseKeyTable denseTable -> denseTable.getKey(groupId);
            case IntKeyTable intTable -> intTable.getKey(groupId);
            case LongKeyTable longTable -> longTable.getKey(groupId);
        };
    }

    private static int putIfAbsent(GroupKeyTable table, long key)
    {
        return switch (table) {
            case DenseKeyTable denseTable -> denseTable.putIfAbsent(key);
            case IntKeyTable intTable -> intTable.putIfAbsent(key);
            case LongKeyTable longTable -> longTable.putIfAbsent(key);
        };
    }

    /**
     * Returns the group id, or -1 if the memory to add the key is not available. The table must have room for one group.
     */
    private int putIfAbsent(int position, ValueBlock block)
    {
        int groupId;
        if (block.isNull(position)) {
            groupId = table.putNullIfAbsent();
        }
        else {
            long key = type.getLong(block, position);
            groupId = putIfAbsent(table, key);
            if (groupId < 0) {
                // for the whole block, because the entries of a dictionary are looked up in any order
                if (!widenOrReplaceDenseTable((DenseKeyTable) table, block, 0) || !ensureHashTableSize(1)) {
                    return -1;
                }
                groupId = putIfAbsent(table, key);
            }
        }
        // increase capacity, if necessary
        if (needRehash()) {
            tryRehash();
        }
        return groupId;
    }

    /**
     * Makes the dense table accept the keys at the positions of the block from {@code offset} on. If they do not fit in a small
     * range, a hash table replaces it, and every group keeps its id. Returns false if the memory for that is not available.
     */
    private boolean widenOrReplaceDenseTable(DenseKeyTable denseTable, ValueBlock block, int offset)
    {
        // The slots are at most 128 KiB. As for the other small buffers, the caller accounts for them after the page.
        if (denseTable.tryWiden(block, offset)) {
            return true;
        }

        boolean is64BitType = is64BitType(type);
        // with room for the next batch, so that the new table does not have to grow at once
        int size = max(expectedSize, denseTable.getGroupCount() + min(block.getPositionCount() - offset, BATCH_SIZE));
        long sizeInBytes = is64BitType ? LongKeyTable.getInitialSizeInBytes(size) : IntKeyTable.getInitialSizeInBytes(size);
        preallocatedMemoryInBytes = sizeInBytes + currentPageSizeInBytes;
        if (!updateMemory.update()) {
            // reserved memory but has exceeded the limit
            return false;
        }

        HashKeyTable hashTable = is64BitType ? new LongKeyTable(size) : new IntKeyTable(size);
        denseTable.copyGroupsTo(hashTable);
        table = hashTable;

        preallocatedMemoryInBytes = 0;
        // release temporary memory reservation
        updateMemory.update();
        return true;
    }

    private boolean tryRehash()
    {
        // An estimate of how much extra memory is needed before we can go ahead and expand the table.
        // This includes the arrays of the larger table as well as the page in progress plus the group ids it returns
        preallocatedMemoryInBytes = table.getGrownSizeInBytes() + currentPageSizeInBytes;
        if (!updateMemory.update()) {
            // reserved memory but has exceeded the limit
            return false;
        }

        table.grow();

        preallocatedMemoryInBytes = 0;
        // release temporary memory reservation
        updateMemory.update();
        return true;
    }

    private boolean needRehash()
    {
        return table.getAvailableGroups() <= 0;
    }

    private void updateDictionaryLookBack(Block dictionary)
    {
        if (dictionaryLookBack == null || dictionaryLookBack.getDictionary() != dictionary) {
            dictionaryLookBack = new DictionaryLookBack(dictionary);
        }
        // the look-back already accounts for the dictionary
        currentPageSizeInBytes -= dictionary.getRetainedSizeInBytes();
    }

    /**
     * Returns the group id, or -1 if the memory to add the key is not available.
     */
    private int registerGroupId(ValueBlock dictionary, int positionInDictionary)
    {
        if (dictionaryLookBack.isProcessed(positionInDictionary)) {
            return dictionaryLookBack.getGroupId(positionInDictionary);
        }

        int groupId = putIfAbsent(positionInDictionary, dictionary);
        if (groupId >= 0) {
            dictionaryLookBack.setProcessed(positionInDictionary, groupId);
        }
        return groupId;
    }

    @VisibleForTesting
    class AddPageWork
            implements Work<Void>
    {
        private final ValueBlock block;

        private int lastPosition;

        public AddPageWork(ValueBlock block)
        {
            this.block = requireNonNull(block, "block is null");
        }

        @Override
        public boolean process()
        {
            int positionCount = block.getPositionCount();
            checkState(lastPosition <= positionCount, "position count out of bound");

            // A dense table can become a hash table, but never the other way around, so each has a loop of its own. In a single loop,
            // the JIT compiler would inline both tables, which can make the loop slower for a hash table. A batch of the dense table
            // is a method of its own to keep this method small.
            while (lastPosition < positionCount && table instanceof DenseKeyTable denseTable) {
                if (!processDenseBatch(denseTable)) {
                    return false;
                }
            }

            int remainingPositions = positionCount - lastPosition;
            while (remainingPositions != 0) {
                int batchSize = min(remainingPositions, BATCH_SIZE);
                if (!ensureHashTableSize(batchSize)) {
                    return false;
                }

                ((HashKeyTable) table).putIfAbsent(block, lastPosition, batchSize);

                lastPosition += batchSize;
                remainingPositions -= batchSize;
            }
            verify(lastPosition == positionCount);
            return true;
        }

        private boolean processDenseBatch(DenseKeyTable denseTable)
        {
            int batchSize = min(block.getPositionCount() - lastPosition, BATCH_SIZE);
            if (!ensureHashTableSize(batchSize)) {
                return false;
            }

            int batchEnd = lastPosition + batchSize;
            lastPosition = denseTable.putIfAbsent(block, lastPosition, batchSize);
            return lastPosition == batchEnd || widenOrReplaceDenseTable(denseTable, block, lastPosition);
        }

        @Override
        public Void getResult()
        {
            throw new UnsupportedOperationException();
        }
    }

    @VisibleForTesting
    class AddDictionaryPageWork
            implements Work<Void>
    {
        private final ValueBlock dictionary;
        private final DictionaryBlock block;

        private int lastPosition;

        public AddDictionaryPageWork(DictionaryBlock block)
        {
            this.block = requireNonNull(block, "block is null");
            this.dictionary = block.getDictionary();
            updateDictionaryLookBack(dictionary);
        }

        @Override
        public boolean process()
        {
            int positionCount = block.getPositionCount();
            checkState(lastPosition <= positionCount, "position count out of bound");

            // needRehash() == true indicates we have reached capacity boundary and a rehash is needed.
            // We can only proceed if tryRehash() successfully did a rehash.
            if (needRehash() && !tryRehash()) {
                return false;
            }

            // putIfAbsent will rehash automatically if rehash is needed, unless there isn't enough memory to do so.
            // Therefore needRehash will not generally return true even if we have just crossed the capacity boundary.
            while (lastPosition < positionCount && !needRehash()) {
                int positionInDictionary = block.getId(lastPosition);
                if (registerGroupId(dictionary, positionInDictionary) < 0) {
                    return false;
                }
                lastPosition++;
            }
            return lastPosition == positionCount;
        }

        @Override
        public Void getResult()
        {
            throw new UnsupportedOperationException();
        }
    }

    @VisibleForTesting
    class AddRunLengthEncodedPageWork
            implements Work<Void>
    {
        private final RunLengthEncodedBlock block;

        private boolean finished;

        public AddRunLengthEncodedPageWork(RunLengthEncodedBlock block)
        {
            this.block = requireNonNull(block, "block is null");
        }

        @Override
        public boolean process()
        {
            checkState(!finished);
            if (block.getPositionCount() == 0) {
                finished = true;
                return true;
            }

            // needRehash() == true indicates we have reached capacity boundary and a rehash is needed.
            // We can only proceed if tryRehash() successfully did a rehash.
            if (needRehash() && !tryRehash()) {
                return false;
            }

            // Only needs to process the first row since it is Run Length Encoded
            finished = putIfAbsent(0, block.getValue()) >= 0;

            return finished;
        }

        @Override
        public Void getResult()
        {
            throw new UnsupportedOperationException();
        }
    }

    @VisibleForTesting
    class GetGroupIdsWork
            implements Work<int[]>
    {
        private final int[] groupIds;
        private final ValueBlock block;

        private boolean finished;
        private int lastPosition;

        public GetGroupIdsWork(ValueBlock block)
        {
            this.block = requireNonNull(block, "block is null");
            this.groupIds = new int[block.getPositionCount()];
        }

        @Override
        public boolean process()
        {
            int positionCount = block.getPositionCount();
            checkState(lastPosition <= positionCount, "position count out of bound");
            checkState(!finished);

            // two loops for the reason given in AddPageWork
            while (lastPosition < positionCount && table instanceof DenseKeyTable denseTable) {
                if (!processDenseBatch(denseTable)) {
                    return false;
                }
            }

            int remainingPositions = positionCount - lastPosition;
            while (remainingPositions != 0) {
                int batchSize = min(remainingPositions, BATCH_SIZE);
                if (!ensureHashTableSize(batchSize)) {
                    return false;
                }

                ((HashKeyTable) table).putIfAbsent(block, lastPosition, batchSize, groupIds);

                lastPosition += batchSize;
                remainingPositions -= batchSize;
            }
            verify(lastPosition == positionCount);
            return true;
        }

        private boolean processDenseBatch(DenseKeyTable denseTable)
        {
            int batchSize = min(block.getPositionCount() - lastPosition, BATCH_SIZE);
            if (!ensureHashTableSize(batchSize)) {
                return false;
            }

            int batchEnd = lastPosition + batchSize;
            lastPosition = denseTable.putIfAbsent(block, lastPosition, batchSize, groupIds);
            return lastPosition == batchEnd || widenOrReplaceDenseTable(denseTable, block, lastPosition);
        }

        @Override
        public int[] getResult()
        {
            checkState(lastPosition == block.getPositionCount(), "process has not yet finished");
            checkState(!finished, "result has produced");
            finished = true;
            return groupIds;
        }
    }

    @VisibleForTesting
    class GetDictionaryGroupIdsWork
            implements Work<int[]>
    {
        private final int[] groupIds;
        private final ValueBlock dictionary;
        private final DictionaryBlock block;

        private boolean finished;
        private int lastPosition;

        public GetDictionaryGroupIdsWork(DictionaryBlock block)
        {
            this.block = requireNonNull(block, "block is null");
            this.dictionary = block.getDictionary();
            updateDictionaryLookBack(dictionary);

            this.groupIds = new int[block.getPositionCount()];
        }

        @Override
        public boolean process()
        {
            int positionCount = block.getPositionCount();
            checkState(lastPosition <= positionCount, "position count out of bound");
            checkState(!finished);

            // needRehash() == true indicates we have reached capacity boundary and a rehash is needed.
            // We can only proceed if tryRehash() successfully did a rehash.
            if (needRehash() && !tryRehash()) {
                return false;
            }

            // putIfAbsent will rehash automatically if rehash is needed, unless there isn't enough memory to do so.
            // Therefore needRehash will not generally return true even if we have just crossed the capacity boundary.
            while (lastPosition < positionCount && !needRehash()) {
                int positionInDictionary = block.getId(lastPosition);
                int groupId = registerGroupId(dictionary, positionInDictionary);
                if (groupId < 0) {
                    return false;
                }
                groupIds[lastPosition] = groupId;
                lastPosition++;
            }
            return lastPosition == positionCount;
        }

        @Override
        public int[] getResult()
        {
            checkState(lastPosition == block.getPositionCount(), "process has not yet finished");
            checkState(!finished, "result has produced");
            finished = true;
            return groupIds;
        }
    }

    @VisibleForTesting
    class GetRunLengthEncodedGroupIdsWork
            implements Work<int[]>
    {
        private final RunLengthEncodedBlock block;

        int groupId = -1;
        private boolean processFinished;
        private boolean resultProduced;

        public GetRunLengthEncodedGroupIdsWork(RunLengthEncodedBlock block)
        {
            this.block = requireNonNull(block, "block is null");
        }

        @Override
        public boolean process()
        {
            checkState(!processFinished);
            if (block.getPositionCount() == 0) {
                processFinished = true;
                return true;
            }

            // needRehash() == true indicates we have reached capacity boundary and a rehash is needed.
            // We can only proceed if tryRehash() successfully did a rehash.
            if (needRehash() && !tryRehash()) {
                return false;
            }

            // Only needs to process the first row since it is Run Length Encoded
            groupId = putIfAbsent(0, block.getValue());
            processFinished = groupId >= 0;
            return processFinished;
        }

        @Override
        public int[] getResult()
        {
            checkState(processFinished);
            checkState(!resultProduced);
            resultProduced = true;

            int[] result = new int[block.getPositionCount()];
            Arrays.fill(result, groupId);
            return result;
        }
    }

    private boolean ensureHashTableSize(int batchSize)
    {
        while (table.getAvailableGroups() < batchSize) {
            if (!tryRehash()) {
                return false;
            }
        }
        return true;
    }
}
