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

import io.trino.spi.block.Bitmap;
import io.trino.spi.block.IntArrayBlock;
import io.trino.spi.block.LongArrayBlock;
import io.trino.spi.block.ValueBlock;

import java.util.Arrays;

import static io.airlift.slice.SizeOf.instanceSize;
import static io.airlift.slice.SizeOf.sizeOf;
import static io.airlift.slice.SizeOf.sizeOfIntArray;
import static it.unimi.dsi.fastutil.HashCommon.nextPowerOfTwo;
import static java.lang.Math.clamp;
import static java.lang.Math.max;
import static java.lang.Math.min;

/**
 * Keys in a small range. The slot of a key is its distance from the smallest key of the range, so a lookup is one load, without
 * a hash and without a comparison of keys. The table starts with an empty range, which {@link #tryWiden} extends.
 */
final class DenseKeyTable
        extends GroupKeyTable
{
    private static final int INSTANCE_SIZE = instanceSize(DenseKeyTable.class);

    // with a key in every slot and the null group, the largest group id plus one still fits in a char
    private static final int MAX_SLOTS = Character.MAX_VALUE - 1;
    private static final int MIN_SLOTS = 16;
    private static final int MIN_KEYS_LENGTH = 1024;

    // the key of slot 0
    private long base;
    // indexed by the slot, zero when the slot is empty; null once the output is being released
    private char[] groupIdsPlusOne;

    // Keys are stored as their distance from the origin, which is set once. All of them are in one small range, so it fits.
    private long origin;
    private int[] keysByGroupId;

    // reusable array that takes the group ids of a batch when the caller does not need them
    private int[] ignoredGroupIds;

    public DenseKeyTable()
    {
        groupIdsPlusOne = new char[0];
        // room for the null group
        keysByGroupId = new int[1];
        updateMaxGroupCount();
    }

    private DenseKeyTable(DenseKeyTable other)
    {
        super(other);
        base = other.base;
        groupIdsPlusOne = other.groupIdsPlusOne == null ? null : other.groupIdsPlusOne.clone();
        origin = other.origin;
        keysByGroupId = other.keysByGroupId.clone();
    }

    @Override
    public GroupKeyTable copy()
    {
        return new DenseKeyTable(this);
    }

    @Override
    public long getRetainedSizeInBytes()
    {
        return INSTANCE_SIZE + sizeOf(groupIdsPlusOne) + sizeOf(keysByGroupId) + sizeOf(ignoredGroupIds);
    }

    @Override
    public long getKey(int groupId)
    {
        return groupId == getNullGroupId() ? 0 : origin + keysByGroupId[groupId];
    }

    @Override
    public void releaseSlots()
    {
        groupIdsPlusOne = null;
        ignoredGroupIds = null;
    }

    @Override
    public boolean isReleased()
    {
        return groupIdsPlusOne == null;
    }

    @Override
    public int getCapacity()
    {
        return groupIdsPlusOne.length;
    }

    @Override
    public long getGrownSizeInBytes()
    {
        return sizeOfIntArray(calculateGrownKeysLength());
    }

    @Override
    public void grow()
    {
        keysByGroupId = Arrays.copyOf(keysByGroupId, calculateGrownKeysLength());
        updateMaxGroupCount();
    }

    private int calculateGrownKeysLength()
    {
        // at most a key for each slot, and null
        return min(max(keysByGroupId.length * 2, MIN_KEYS_LENGTH), groupIdsPlusOne.length + 1);
    }

    private void updateMaxGroupCount()
    {
        // With room for a key in every slot, and null, there is no limit: a key without a slot is refused before it gets a group.
        setMaxGroupCount(keysByGroupId.length > groupIdsPlusOne.length ? Integer.MAX_VALUE : keysByGroupId.length);
    }

    /**
     * Extends the range to the keys at the positions of the block from {@code offset} on. Returns false, and leaves the table as
     * it is, if the range would be too large.
     */
    public boolean tryWiden(ValueBlock block, int offset)
    {
        KeyRange usedRange = getUsedRange();
        KeyRange range = usedRange.union(KeyRange.ofKeys(block, offset));
        if (range.isLargerThan(MAX_SLOTS)) {
            return false;
        }
        range = range.expand(clamp(nextPowerOfTwo(range.size()), MIN_SLOTS, MAX_SLOTS), usedRange, block);

        char[] newGroupIdsPlusOne = new char[range.size()];
        if (usedRange.isEmpty()) {
            origin = range.first();
        }
        else {
            System.arraycopy(groupIdsPlusOne, (int) (usedRange.first() - base), newGroupIdsPlusOne, (int) (usedRange.first() - range.first()), usedRange.size());
        }
        base = range.first();
        groupIdsPlusOne = newGroupIdsPlusOne;
        updateMaxGroupCount();
        return true;
    }

    /**
     * Returns the range of the keys that have a group, without the empty slots at both ends.
     */
    private KeyRange getUsedRange()
    {
        int first = 0;
        int last = groupIdsPlusOne.length - 1;
        while (first <= last && groupIdsPlusOne[first] == 0) {
            first++;
        }
        while (first < last && groupIdsPlusOne[last] == 0) {
            last--;
        }
        return first > last ? KeyRange.empty() : new KeyRange(base + first, base + last);
    }

    /**
     * Adds every group to an empty table, which gives each the same group id.
     */
    public void copyGroupsTo(HashKeyTable table)
    {
        for (int groupId = 0; groupId < getGroupCount(); groupId++) {
            if (groupId == getNullGroupId()) {
                table.putNullIfAbsent();
            }
            else {
                table.putIfAbsent(getKey(groupId));
            }
        }
    }

    @Override
    public int putIfAbsent(long key)
    {
        long distance = key - base;
        if (Long.compareUnsigned(distance, groupIdsPlusOne.length) >= 0) {
            return -1;
        }
        int slot = (int) distance;
        int groupIdPlusOne = groupIdsPlusOne[slot];
        if (groupIdPlusOne == 0) {
            groupIdPlusOne = addSlot(slot);
        }
        return groupIdPlusOne - 1;
    }

    /**
     * Same as {@link #putIfAbsent(ValueBlock, int, int, int[])} for a caller that does not need the group ids.
     */
    public int putIfAbsent(ValueBlock block, int offset, int length)
    {
        if (ignoredGroupIds == null || ignoredGroupIds.length < length) {
            ignoredGroupIds = new int[length];
        }
        // the group ids are written at the positions of the keys, so the batch has to start at zero
        return offset + putIfAbsent(block.getRegion(offset, length), 0, length, ignoredGroupIds);
    }

    /**
     * Adds the keys at {@code length} positions of the block, starting at {@code offset}, and writes the group id of each
     * to the same position of {@code groupIds}. The table must have room for {@code length} new groups. Returns the end of these
     * positions, or the first one with a key outside of the range, which is not added.
     */
    public int putIfAbsent(ValueBlock block, int offset, int length, int[] groupIds)
    {
        int end = offset + length;
        Bitmap validity = block.getValidityBitmap().orElse(null);
        if (validity == null && block instanceof IntArrayBlock ints) {
            return putInts(ints.getRawValues(), ints.getRawValuesOffset(), offset, end, groupIds);
        }
        if (validity == null && block instanceof LongArrayBlock longs) {
            return putLongs(longs.getRawValues(), longs.getRawValuesOffset(), offset, end, groupIds);
        }

        for (int position = offset; position < end; position++) {
            int groupId;
            if (validity == null || validity.isSet(position)) {
                groupId = putIfAbsent(KeyRange.getKey(block, position));
                if (groupId < 0) {
                    return position;
                }
            }
            else {
                groupId = putNullIfAbsent();
            }
            groupIds[position] = groupId;
        }
        return end;
    }

    private int putInts(int[] values, int valuesOffset, int offset, int end, int[] groupIds)
    {
        char[] groupIdsPlusOne = this.groupIdsPlusOne;
        int base = (int) this.base;
        for (int position = offset; position < end; position++) {
            // The distance can wrap around, but a key outside of the range never gets a slot that way, because the slots do not go
            // past the end of the type, see KeyRange.expand.
            int slot = values[valuesOffset + position] - base;
            if (Integer.compareUnsigned(slot, groupIdsPlusOne.length) >= 0) {
                return position;
            }
            int groupIdPlusOne = groupIdsPlusOne[slot];
            if (groupIdPlusOne == 0) {
                groupIdPlusOne = addSlot(slot);
            }
            groupIds[position] = groupIdPlusOne - 1;
        }
        return end;
    }

    private int putLongs(long[] values, int valuesOffset, int offset, int end, int[] groupIds)
    {
        char[] groupIdsPlusOne = this.groupIdsPlusOne;
        long base = this.base;
        for (int position = offset; position < end; position++) {
            long distance = values[valuesOffset + position] - base;
            if (Long.compareUnsigned(distance, groupIdsPlusOne.length) >= 0) {
                return position;
            }
            int slot = (int) distance;
            int groupIdPlusOne = groupIdsPlusOne[slot];
            if (groupIdPlusOne == 0) {
                groupIdPlusOne = addSlot(slot);
            }
            groupIds[position] = groupIdPlusOne - 1;
        }
        return end;
    }

    /**
     * Adds a group for the key of an empty slot, and returns its group id plus one.
     */
    private int addSlot(int slot)
    {
        int groupId = addGroup();
        keysByGroupId[groupId] = (int) (base + slot - origin);
        groupIdsPlusOne[slot] = (char) (groupId + 1);
        return groupId + 1;
    }
}
