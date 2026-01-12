import { useAnnotationStore } from '../stores/annotationStore';
import { removeObject, setObjectCategory } from '../services/api';
import { Trash2, Tag, Circle } from 'lucide-react';

export function ObjectList() {
  const {
    sessionId,
    objects,
    currentObjId,
    nextObjId,
    categories,
    setCurrentObjId,
    removeObject: removeObjectFromStore,
    updateObjectCategory,
    setLoading,
    setError,
  } = useAnnotationStore();

  const handleSelectObject = (objId: number | null) => {
    setCurrentObjId(objId);
  };

  const handleRemoveObject = async (objId: number) => {
    if (!sessionId) return;

    if (!confirm(`Remove object ${objId}? This will remove it from all frames.`)) return;

    try {
      setLoading(true);
      await removeObject(sessionId, objId);
      removeObjectFromStore(objId);
    } catch (err) {
      setError('Failed to remove object');
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const handleCategoryChange = async (objId: number, categoryName: string) => {
    if (!sessionId) return;

    try {
      await setObjectCategory(sessionId, objId, categoryName);
      updateObjectCategory(objId, categoryName);
    } catch (err) {
      setError('Failed to update category');
      console.error(err);
    }
  };

  return (
    <div className="flex flex-col h-full">
      <div className="p-4 border-b border-dark-700">
        <h3 className="text-xs font-medium text-dark-400 uppercase">Objects</h3>
      </div>

      <div className="flex-1 overflow-y-auto p-2">
        {/* New object button */}
        <button
          onClick={() => handleSelectObject(null)}
          className={`w-full p-3 rounded-lg mb-2 flex items-center gap-3 transition-colors ${
            currentObjId === null
              ? 'bg-primary-500/20 border border-primary-500/50'
              : 'bg-dark-800 hover:bg-dark-700 border border-transparent'
          }`}
        >
          <div className="w-8 h-8 rounded-full bg-dark-600 flex items-center justify-center">
            <Circle className="w-4 h-4 text-dark-300" strokeWidth={2} />
          </div>
          <div className="flex-1 text-left">
            <div className="text-sm text-dark-200">New Object</div>
            <div className="text-xs text-dark-400">ID: {nextObjId}</div>
          </div>
        </button>

        {/* Object list */}
        {objects.map((obj) => (
          <div
            key={obj.obj_id}
            className={`p-3 rounded-lg mb-2 transition-colors ${
              currentObjId === obj.obj_id
                ? 'bg-dark-700 border border-dark-500'
                : 'bg-dark-800 hover:bg-dark-700 border border-transparent'
            }`}
          >
            <div
              className="flex items-center gap-3 cursor-pointer"
              onClick={() => handleSelectObject(obj.obj_id)}
            >
              <div
                className="w-8 h-8 rounded-full flex items-center justify-center"
                style={{ backgroundColor: obj.color + '40' }}
              >
                <div
                  className="w-4 h-4 rounded-full"
                  style={{ backgroundColor: obj.color }}
                />
              </div>
              <div className="flex-1">
                <div className="text-sm text-dark-200">Object {obj.obj_id}</div>
                <div className="text-xs text-dark-400">{obj.category_name}</div>
              </div>
            </div>

            {/* Category selector and delete button */}
            <div className="mt-2 flex items-center gap-2">
              <select
                value={obj.category_name}
                onChange={(e) => handleCategoryChange(obj.obj_id, e.target.value)}
                onClick={(e) => e.stopPropagation()}
                className="flex-1 bg-dark-700 border border-dark-600 rounded px-2 py-1 text-xs text-dark-200"
              >
                {categories.map((cat) => (
                  <option key={cat.id} value={cat.name}>
                    {cat.name}
                  </option>
                ))}
                {!categories.find((c) => c.name === obj.category_name) && (
                  <option value={obj.category_name}>{obj.category_name}</option>
                )}
              </select>
              <button
                onClick={(e) => {
                  e.stopPropagation();
                  handleRemoveObject(obj.obj_id);
                }}
                className="p-1.5 text-dark-400 hover:text-red-400 hover:bg-red-500/10 rounded transition-colors"
                title="Remove object"
              >
                <Trash2 className="w-4 h-4" />
              </button>
            </div>
          </div>
        ))}

        {objects.length === 0 && (
          <div className="text-center py-8 text-dark-400 text-sm">
            <Tag className="w-8 h-8 mx-auto mb-2 opacity-50" />
            No objects yet
            <div className="text-xs mt-1">Use text or click prompts to add objects</div>
          </div>
        )}
      </div>

      {/* Category management */}
      <div className="p-4 border-t border-dark-700">
        <h3 className="text-xs font-medium text-dark-400 uppercase mb-2">Categories</h3>
        <div className="flex flex-wrap gap-1">
          {categories.map((cat) => (
            <span
              key={cat.id}
              className="px-2 py-1 bg-dark-700 rounded text-xs text-dark-300"
            >
              {cat.name}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}
